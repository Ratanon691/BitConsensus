"""
Ablation (Chapter 4.6): the DCDD routing function against plain geometric routing.

ONE variable changes -- how a candidate cluster is scored when a document is routed to it:

  arm=dcdd      (proposed)  DCDD = alpha * masked semantic distance + (1 - alpha) * normalised Hamming,
                            with alpha = min(signal density / sd_ref, 1) taken from the candidate's mask.
  arm=geometric (ablation)  the same expression with alpha forced to 0, i.e. normalised Hamming alone.

Everything else is untouched, and that is the point: the mask is still built, health and semantic
strength are still computed from it, split and merge decisions still consult it, and the hierarchy is
derived the same way. Only the ROUTING score changes. So the question is narrow -- does consulting a
cluster's semantic signature change where documents are placed, and does that placement matter?

Note that retrieval is unaffected in both arms. Section 3.7 ranks entry points, base clusters and
documents by Hamming distance alone, so the routing function can only act through the structure it
builds during ingestion. Any difference measured here is therefore a difference in placement.

src/ is NEVER modified. The ablation arm rebinds `DCDD_abs` in every module namespace holding a
reference to it: live_ingestion (document routing), maintenance_func (absorption candidate scoring)
and retriever. `norm_mask_dist_cal`, which MH_split uses to partition a cluster's documents between two
anchors, is deliberately left alone -- that is a split mechanism, not a routing function.

usage:
  python -m scripts.ablations.ablation_dcdd_script --arm=dcdd --seed=0 --n=100000 \
     --data=cqa:dataset/cqadupstack/android,dataset/cqadupstack/english,dataset/cqadupstack/gaming
  python -m scripts.ablations.ablation_dcdd_script --arm=geometric --seed=0 --n=100000 --data=cqa:...
run both arms at seeds 0, 1 and 2; the table reports the mean.
"""
import sys

import torch

from src.config import D, device
from src.utils import distance_func, live_ingestion, maintenance_func, retriever
from scripts.provenance import check_design_provenance, assert_int16_accumulator
from src.utils.bitops import hamming_weight
from scripts.eval_common import (active_base_ids, build_index, load_corpus_and_queries,
                                 measure_budget_sweep, measure_quality, measure_self_miss,
                                 measure_structure, print_budget_sweep, report, route_context,
                                 route_open, score_run)


def get_arg(flag, default=None):
    return next((a.split("=", 1)[1] for a in sys.argv if a.startswith(flag + "=")), default)


arm = get_arg("--arm", "dcdd")
seed = int(get_arg("--seed", "0"))
target_n = int(get_arg("--n", "100000"))
data_spec = get_arg("--data", "agnews")
open_supers = int(get_arg("--open-supers", "3"))
budget_docs = int(get_arg("--budget", "5000"))
if arm not in ("dcdd", "geometric"):
    raise SystemExit("--arm must be dcdd (proposed) or geometric (ablation)")


def geometric_only(manager, unpacked_doc_vec, unpacked_centroid_matrix, mask_matrix, dimensions=D):
    """DCDD with alpha pinned to 0: the normalised Hamming term alone. Same signature and same return
    shape as DCDD_abs, so every call site is unaffected apart from the value it receives."""
    xor_result = torch.bitwise_xor(unpacked_doc_vec, unpacked_centroid_matrix)
    return torch.sum(xor_result, dim=1) * (1.0 / dimensions)


if arm == "geometric":
    for module in (distance_func, live_ingestion, maintenance_func, retriever):
        module.DCDD_abs = geometric_only
    print("[arm=geometric] routing rebound to normalised Hamming (alpha = 0); the mask is still built "
          "and still drives health, splits and merges")
else:
    print("[arm=dcdd] proposed routing: alpha-weighted semantic gating over the cluster's mask")

# ---------------------------------------------------------------- split instrumentation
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
    """Counts ingestion-time cluster creation: a document that no existing cluster would admit."""
    from src.manager import Manager
    real_spawn = Manager.spawn_base_cluster

    def counting_spawn(self, packed_doc_bi_hv, doc_id, parent_id=None):
        if parent_id is None:
            spawn_count["n"] += 1
        return real_spawn(self, packed_doc_bi_hv, doc_id, parent_id)

    Manager.spawn_base_cluster = counting_spawn


def answerable_from(qrels_map, pos_to_docid):
    """Stream position at which each query becomes fair to score: the last of its relevant documents to
    arrive. Scoring a query before that point measures coverage, not structure."""
    position_of = {document_id: position for position, document_id in enumerate(pos_to_docid)}
    answerable = {}
    for query_id, relevant in qrels_map.items():
        positions = [position_of[d] for d in relevant if d in position_of]
        answerable[query_id] = max(positions) if positions else -1
    return answerable


def measure_checkpoint(manager, present):
    """Fair nDCG@10 and self-miss at the operating budget, on the natural state left by streaming."""
    if not qrels:
        return None, None
    context = route_context(manager)
    run, scored = {}, {}
    for query_index, query_id in enumerate(query_ids):
        arrives_at = answer_from[query_id]
        if arrives_at < 0 or arrives_at >= present:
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
    self_miss, _ = measure_self_miss(manager, context, open_supers, budget_docs)
    return ndcg, self_miss


def cycle_record(manager, cycle_number):
    base_ids = active_base_ids(manager)
    sizes = sorted((len(manager.base_cluster_list[b].doc_ids_list) for b in base_ids), reverse=True)
    row = {"cycle": cycle_number, "documents": int(manager.global_doc_count), "clusters": len(base_ids),
           "largest": sizes[0] if sizes else 0,
           "median": sizes[len(sizes) // 2] if sizes else 0,
           "MH_splits": split_counts["MH"], "MU_splits": split_counts["MU"],
           "spawns": spawn_count["n"]}
    split_counts["MH"] = split_counts["MU"] = spawn_count["n"] = 0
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
print(f"  {'cycle':>5} | {'docs':>7} | {'clusters':>8} | {'largest':>7} | {'median':>6} | "
      f"{'MH spl':>6} | {'MU spl':>6} | {'spawns':>6} | {'nDCG@10':>7} | {'self-miss':>9}")
for row in cost["trace"]:
    ndcg = row.get("ndcg")
    miss = row.get("self_miss")
    print(f"  {row['cycle']:>5} | {row['documents']:>7} | {row['clusters']:>8} | {row['largest']:>7} | "
          f"{row['median']:>6} | {row['MH_splits']:>6} | {row['MU_splits']:>6} | {row['spawns']:>6} | "
          f"{('%.3f' % ndcg) if ndcg is not None else '-':>7} | "
          f"{('%.1f%%' % (miss * 100)) if miss is not None else '-':>9}")

budgets = [500, 1000, 2000, 5000, 10000]
context = route_context(manager)
sweep_rows = measure_budget_sweep(manager, context, open_supers, budgets,
                                  query_vectors.to(device) if qrels else None,
                                  query_ids, qrels, pos_to_docid)
print_budget_sweep(sweep_rows)

structure = measure_structure(manager)
reachability = measure_self_miss(manager, context, open_supers, budget_docs)
quality = (measure_quality(manager, context, query_vectors.to(device), query_ids, qrels, pos_to_docid,
                           open_supers, budget_docs) if qrels else None)
total_spawns = sum(row["spawns"] for row in cost["trace"])
total_splits = sum(row["MH_splits"] + row["MU_splits"] for row in cost["trace"])
extra = {"clusters_created": f"{total_spawns} by ingestion spawn, {total_splits} by maintenance split",
         "_budget_sweep": sweep_rows}
report("dcdd", arm, seed, structure, reachability, quality, cost, extra=extra)
