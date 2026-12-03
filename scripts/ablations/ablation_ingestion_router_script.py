"""
Ablation (Chapter 4.6): decoupling the hierarchy from the ingestion path.

ONE variable changes -- which clusters an arriving document is scored against:

  arm=global       (proposed)  DCDD against EVERY active base cluster. Cost is O(#base) and grows with
                               the corpus; the supercluster hierarchy is used only at retrieval.
  arm=hierarchical (ablation)  the retrieval path applied to ingestion: rank the entry points
                               (superclusters UNION super-less base clusters) by Hamming, open the t
                               nearest, and score DCDD only against their children.

Everything after the candidate set is identical in both arms: the same DCDD score, the same per-cluster
assignment threshold, the same spawn-on-no-passing-candidate rule, the same accumulator and centroid
updates. Maintenance is untouched, so splits, merges and supercluster derivation behave the same way.

Secondary assignment follows the same pruning, because a deployable hierarchical design would prune it:
leaving it global means still scanning every base centroid for the proximity radius on every document,
which is the O(#base) cost the hierarchy exists to avoid. The pruned arm therefore gets no safety net the
global arm does not pay for. `--global-secondaries` keeps secondaries over every active cluster instead,
which isolates the primary-assignment path alone but credits the pruned arm with a scan it never performs.

src/ is NEVER modified. The ablation arm rebinds `live_ingestion.doc_routing`, which is also what
`orphan_reassignment` calls during a maintenance cycle, so re-routed orphans follow the same rule.

usage:
  python -m scripts.ablations.ablation_ingestion_router_script --arm=hierarchical --seed=0 --n=100000 \
     --data=cqa:dataset/cqadupstack/android,dataset/cqadupstack/english,dataset/cqadupstack/gaming
  python -m scripts.ablations.ablation_ingestion_router_script --arm=hierarchical --seed=0 --t=1 --data=cqa:...
run t = 2 and t = 1 at seeds 0, 1 and 2; the proposed design is the `dcdd` arm of the DCDD ablation.

The global arm is identical to the `dcdd` arm of ablation_dcdd_script (same build path, same
measurements), so it need not be rebuilt -- compare against bench_tmp/ablation_dcdd_dcdd_s<seed>.json.
Run it here only if a self-contained baseline is wanted.
"""
import sys

import torch

from src.config import D, device, secondary_cap, secondary_margin
from src.utils import live_ingestion
from src.utils.bitops import batch_unpacking_bits, hamming_weight, single_unpacking_bits
from src.utils.distance_func import DCDD_abs
from scripts.provenance import check_design_provenance, assert_int16_accumulator
from scripts.eval_common import (active_base_ids, build_index, load_corpus_and_queries,
                                 measure_budget_sweep, measure_quality, measure_self_miss,
                                 measure_structure, print_budget_sweep, report, route_context,
                                 route_open, score_run)


def get_arg(flag, default=None):
    return next((a.split("=", 1)[1] for a in sys.argv if a.startswith(flag + "=")), default)


arm = get_arg("--arm", "hierarchical")
seed = int(get_arg("--seed", "0"))
target_n = int(get_arg("--n", "100000"))
data_spec = get_arg("--data", "agnews")
entry_points = int(get_arg("--t", "2"))            # entry points opened at ingestion
# At 100,000 documents the index settles at 3 superclusters, so t = 3 would open every entry and
# prune nothing. t = 2 scores roughly two thirds of the clusters, t = 1 roughly one third.
open_supers = int(get_arg("--open-supers", "3"))
budget_docs = int(get_arg("--budget", "5000"))
if arm not in ("global", "hierarchical"):
    raise SystemExit("--arm must be global (proposed) or hierarchical (ablation)")

real_doc_routing = live_ingestion.doc_routing
candidates_scored = {"total": 0, "documents": 0}
fallbacks = {"no_hierarchy": 0, "empty_entry": 0}
global_secondaries = "--global-secondaries" in sys.argv


def hierarchical_routing(manager, packed_doc_vec, doc_id):
    """Primary assignment restricted to the children of the t nearest entry points. Identical to the
    proposed path in every other respect, including the threshold test, the spawn rule and the global
    secondary search."""
    every_active = active_base_ids(manager)
    super_ids = list(manager.top_down_map.keys())
    super_less_ids = list(manager.super_less_base_cluster)
    width = manager.packed_base_centroid_matrix.shape[1]
    dtype = manager.packed_base_centroid_matrix.dtype
    super_centroids = (manager.packed_sup_centroid_matrix[torch.tensor(super_ids, dtype=torch.int64, device=device)]
                       if super_ids else torch.empty((0, width), dtype=dtype, device=device))
    super_less_centroids = (manager.packed_base_centroid_matrix[torch.tensor(super_less_ids, dtype=torch.int64, device=device)]
                            if super_less_ids else torch.empty((0, width), dtype=dtype, device=device))
    entry_centroids = torch.cat([super_centroids, super_less_centroids])
    entry_children = [manager.top_down_map[s] for s in super_ids] + [[b] for b in super_less_ids]

    if entry_centroids.shape[0] == 0:                      # no hierarchy yet: fall back to the full set
        candidate_ids = every_active
        fallbacks["no_hierarchy"] += 1
    else:
        entry_distance = hamming_weight(torch.bitwise_xor(packed_doc_vec, entry_centroids))
        chosen = torch.topk(entry_distance, min(entry_points, entry_centroids.shape[0]),
                            largest=False).indices.tolist()
        live = set(every_active)
        candidate_ids = sorted({child for entry in chosen for child in entry_children[entry] if child in live})
        if not candidate_ids:
            # the opened entries hold no live cluster: let the document spawn rather than silently
            # reverting to a global scan, which would credit the arm with work it did not do
            candidate_ids = []
            fallbacks["empty_entry"] += 1

    candidates_scored["total"] += len(candidate_ids)
    candidates_scored["documents"] += 1

    if not candidate_ids:
        primary_cluster_idx = manager.spawn_base_cluster(packed_doc_vec, doc_id).base_cluster_id
    else:
        candidate_tensor = torch.tensor(candidate_ids, dtype=torch.int32, device=manager.device)
        unpacked_doc = single_unpacking_bits(packed_doc_vec, D)
        unpacked_centroids = batch_unpacking_bits(manager.packed_base_centroid_matrix[candidate_tensor], D)
        score = DCDD_abs(manager, unpacked_doc, unpacked_centroids,
                         manager.base_mask_matrix[candidate_tensor], D)
        passing = score <= manager.base_cluster_assignment_threshold_tensor[candidate_tensor]
        if not passing.any():
            primary_cluster_idx = manager.spawn_base_cluster(packed_doc_vec, doc_id).base_cluster_id
        else:
            primary_cluster_idx = candidate_tensor[passing][torch.argmin(score[passing])].item()
            manager.bundling(primary_cluster_idx, packed_doc_vec, doc_id)
            manager.cal_base_centroid(primary_cluster_idx)

    # secondary candidates come from the same pruned set, so the arm pays for exactly what it scans;
    # a spawned primary is included so the document can still attach to its neighbours
    if global_secondaries:
        secondary_pool = active_base_ids(manager)
    else:
        secondary_pool = sorted(set(candidate_ids) | {primary_cluster_idx})
    all_active_tensor = torch.tensor(secondary_pool, dtype=torch.int32, device=manager.device)
    distance = hamming_weight(torch.bitwise_xor(packed_doc_vec, manager.packed_base_centroid_matrix))
    radius = distance[primary_cluster_idx] * (1 + secondary_margin)
    active_distance = distance[all_active_tensor]
    within = (active_distance <= radius) & (all_active_tensor != primary_cluster_idx)
    secondary_ids, secondary_distance = all_active_tensor[within], active_distance[within]
    take = min(secondary_cap - 1, secondary_ids.numel())
    if take > 0:
        nearest = torch.topk(secondary_distance, take, largest=False).indices
        chosen_secondaries = secondary_ids[nearest]
        manager.secondary_base_idx_tensor[doc_id, :take] = chosen_secondaries.to(
            manager.secondary_base_idx_tensor.device, manager.secondary_base_idx_tensor.dtype)
        for secondary_idx in chosen_secondaries.tolist():
            manager.base_cluster_list[secondary_idx].secondary_doc_ids_list.append(doc_id)


def counting_global_routing(manager, packed_doc_vec, doc_id):
    candidates_scored["total"] += len(active_base_ids(manager))
    candidates_scored["documents"] += 1
    return real_doc_routing(manager, packed_doc_vec, doc_id)


if arm == "hierarchical":
    live_ingestion.doc_routing = hierarchical_routing
    print(f"[arm=hierarchical] ingestion scores only the children of the {entry_points} nearest entry "
          f"points; secondary assignment "
          f"{'stays global (arm is credited with a scan it does not perform)' if global_secondaries else 'is pruned to the same set'}")
else:
    live_ingestion.doc_routing = counting_global_routing
    print("[arm=global] proposed routing: DCDD against every active base cluster")

# ---------------------------------------------------------------- instrumentation
from src.utils import maintenance_func                              # noqa: E402  (after the rebind)

split_counts = {"MH": 0, "MU": 0}
real_MH_split, real_MU_split = maintenance_func.MH_split, maintenance_func.MU_split


def counting_MH_split(manager, cluster_id):
    split_counts["MH"] += 1
    return real_MH_split(manager, cluster_id)


def counting_MU_split(manager, cluster_id):
    split_counts["MU"] += 1
    return real_MU_split(manager, cluster_id)


maintenance_func.MH_split, maintenance_func.MU_split = counting_MH_split, counting_MU_split
spawn_count = {"n": 0}


def install_spawn_counter():
    from src.manager import Manager
    real_spawn = Manager.spawn_base_cluster

    def counting_spawn(self, packed_doc_bi_hv, doc_id, parent_id=None):
        if parent_id is None:
            spawn_count["n"] += 1
        return real_spawn(self, packed_doc_bi_hv, doc_id, parent_id)

    Manager.spawn_base_cluster = counting_spawn


def answerable_from(qrels_map, positions):
    position_of = {document_id: position for position, document_id in enumerate(positions)}
    return {query_id: (max([position_of[d] for d in relevant if d in position_of], default=-1))
            for query_id, relevant in qrels_map.items()}


def measure_checkpoint(manager, present):
    """Fair nDCG@10 and self-miss at the operating budget: a query counts only once all of its relevant
    documents have arrived, so the number reflects structure rather than coverage."""
    if not qrels:
        return None, None
    context = route_context(manager)
    run, scored = {}, {}
    for query_index, query_id in enumerate(query_ids):
        if answer_from[query_id] < 0 or answer_from[query_id] >= present:
            continue
        pool = route_open(manager, context, device_queries[query_index], open_supers, budget_docs)
        pool_tensor = torch.tensor(list(pool), dtype=torch.int64, device=device)
        distance = hamming_weight(torch.bitwise_xor(device_queries[query_index],
                                                    manager.global_packed_doc_matrix[pool_tensor]))
        sorted_distance, sorted_index = torch.sort(distance)
        run[query_id] = {pos_to_docid[p]: float(-d) for p, d in
                         zip(pool_tensor[sorted_index][:100].tolist(), sorted_distance[:100].tolist())}
        scored[query_id] = qrels[query_id]
    ndcg = score_run(run, scored)[0] if run else None
    return ndcg, measure_self_miss(manager, context, open_supers, budget_docs)[0]


def cycle_record(manager, cycle_number):
    base_ids = active_base_ids(manager)
    sizes = sorted((len(manager.base_cluster_list[b].doc_ids_list) for b in base_ids), reverse=True)
    scored_mean = (candidates_scored["total"] / candidates_scored["documents"]
                   if candidates_scored["documents"] else 0.0)
    row = {"cycle": cycle_number, "documents": int(manager.global_doc_count), "clusters": len(base_ids),
           "largest": sizes[0] if sizes else 0, "median": sizes[len(sizes) // 2] if sizes else 0,
           "MH_splits": split_counts["MH"], "MU_splits": split_counts["MU"], "spawns": spawn_count["n"],
           "candidates_scored": scored_mean}
    split_counts["MH"] = split_counts["MU"] = spawn_count["n"] = 0
    candidates_scored["total"] = candidates_scored["documents"] = 0
    row["ndcg"], row["self_miss"] = measure_checkpoint(manager, int(manager.global_doc_count))
    return row


provenance = check_design_provenance()
packed_corpus, query_vectors, query_ids, qrels, pos_to_docid = load_corpus_and_queries(data_spec, target_n)
print(f"data={data_spec} | corpus {tuple(packed_corpus.shape)} | device={device} | "
      f"K={open_supers} budget={budget_docs} SOFT | commit={provenance['commit']}")

device_queries = query_vectors.to(device) if qrels else None
answer_from = answerable_from(qrels, pos_to_docid) if qrels else {}

install_spawn_counter()
manager, cost = build_index(packed_corpus, seed, after_cycle=cycle_record)
assert_int16_accumulator(manager)

print(f"\n  structure per maintenance cycle (Nsplit = {manager.Nsplit:.0f})")
print(f"  {'cycle':>5} | {'docs':>7} | {'clusters':>8} | {'scored/doc':>10} | {'largest':>7} | "
      f"{'median':>6} | {'MH spl':>6} | {'spawns':>6} | {'nDCG@10':>7} | {'self-miss':>9}")
for row in cost["trace"]:
    ndcg, miss = row.get("ndcg"), row.get("self_miss")
    print(f"  {row['cycle']:>5} | {row['documents']:>7} | {row['clusters']:>8} | "
          f"{(('%.1f' % row['candidates_scored']) if row['candidates_scored'] else '-'):>10} | "
          f"{row['largest']:>7} | {row['median']:>6} | "
          f"{row['MH_splits']:>6} | {row['spawns']:>6} | "
          f"{('%.3f' % ndcg) if ndcg is not None else '-':>7} | "
          f"{('%.1f%%' % (miss * 100)) if miss is not None else '-':>9}")

context = route_context(manager)
sweep_rows = measure_budget_sweep(manager, context, open_supers, [500, 1000, 2000, 5000, 10000],
                                  device_queries, query_ids, qrels, pos_to_docid)
print_budget_sweep(sweep_rows)

structure = measure_structure(manager)
reachability = measure_self_miss(manager, context, open_supers, budget_docs)
quality = (measure_quality(manager, context, device_queries, query_ids, qrels, pos_to_docid,
                           open_supers, budget_docs) if qrels else None)
scored_rows = [row["candidates_scored"] for row in cost["trace"] if row["candidates_scored"]]
scored_summary = (f"{sum(scored_rows) / len(scored_rows):.1f} over the stream, "
                  f"{scored_rows[-1]:.1f} in the final interval, against "
                  f"{structure['base_clusters']} live clusters"
                  if scored_rows else "no streamed documents were routed")
extra = {"entry_points": entry_points if arm == "hierarchical" else "all clusters",
         "secondary_scope": "global" if global_secondaries else "pruned to the opened entries",
         "fallbacks": f"{fallbacks['no_hierarchy']} with no hierarchy, "
                      f"{fallbacks['empty_entry']} where the opened entries held no live cluster",
         "candidates_scored_per_doc": scored_summary,
         "clusters_created": f"{sum(r['spawns'] for r in cost['trace'])} by ingestion spawn, "
                             f"{sum(r['MH_splits'] + r['MU_splits'] for r in cost['trace'])} by split",
         "_budget_sweep": sweep_rows}
report("ingestion_router",
       arm if arm == "global" else f"hier_t{entry_points}" + ("_globalsec" if global_secondaries else ""),
       seed,
       structure, reachability, quality, cost, extra=extra)
