"""
Ablation (Chapter 4.6): the mask under CONCEPT DRIFT -- effect-size vs. the legacy NBC statistic.

Why a drift arm exists at all. On a static, single-distribution stream the two masks produce nearly
identical retrieval, because every newly formed cluster is a near-duplicate of an established one and
it does not matter which of them wins a routing contest. Drift is the regime where it does: a genuinely
new topic must form a NEW, SMALL cluster, and that cluster has to win documents away from large,
established clusters in order to grow. Under the legacy statistic a cluster's mask breadth -- and
therefore its DCDD alpha, its routing authority -- scales with its document count, so a young cluster
competes at a structural disadvantage. Under the effect-size statistic every cluster is judged at the
same bar. This script tests whether that difference is visible when the distribution actually shifts.

Protocol: identical to the Chapter 4.3 drift experiment (android -> english -> gaming, production
live_ingestion at the flat epoch_threshold interval, NATURAL state at every checkpoint -- no forced
maintenance before measuring), reusing that script's domain loading and checkpoints so the two are
directly comparable. No FAISS baselines: those already exist in 4.3, and the comparison here is
between the two masks.

At every checkpoint, measured over a sweep of scan budgets (the operating point is one point on it):
    per-domain fair nDCG@10   a query is scored only once all of its relevant documents have arrived
    self-miss                 can a document be reached by its own vector
At every DOMAIN END additionally:
    true-10-NN recall         of the 10 documents that should have been co-located with a document,
                              how many does routing by that document's own vector reach

The number to watch is the NEWEST domain at a tight budget: if the legacy mask makes freshly formed
clusters uncompetitive, the domain currently arriving is where it shows first, while the older
domains -- whose clusters are already large -- hold up.

src/ is NEVER modified; the legacy arm is the same script-side rebind used by ablation_mask_script.

usage:
  python -m scripts.ablations.ablation_mask_drift_script --arm=eff --seed=0
  python -m scripts.ablations.ablation_mask_drift_script --arm=nbc --seed=0
  python -m scripts.ablations.ablation_mask_drift_script --arm=eff --seed=0 --sample 2000   # faster, smaller
  python -m scripts.ablations.ablation_mask_drift_script --arm=eff --pseudo --sample=400    # local smoke test
"""
import json
import os
import random
import sys

import torch

from src.config import Z, device
from src.utils import NBC_health_func, maintenance_func
from scripts.provenance import check_design_provenance, assert_int16_accumulator
from scripts.eval_common import (active_base_ids, route_context, route_open_budgets, score_run,
                                 true_neighbours)
from scripts.drift_curve_script import (DOMAINS, WARMUP_FRAC, K_OPEN, TOP_K, USE_SECONDARIES,
                                        build_stream, checkpoint_positions, load_pseudo_domains,
                                        load_real_domains)

BUDGETS = [500, 1000, 2000, 5000]
SELF_MISS_PROBE = 1000
NEIGHBOUR_PROBE = 1000


def get_arg(flag, default=None):
    for index, argument in enumerate(sys.argv):
        if argument.startswith(flag + "="):
            return argument.split("=", 1)[1]
        if argument == flag and index + 1 < len(sys.argv):
            return sys.argv[index + 1]
    return default


arm = get_arg("--arm", "eff")
seed = int(get_arg("--seed", "0"))
sample = int(get_arg("--sample", "0"))
router = get_arg("--router", "global")             # global = the proposed design; hierarchical = the variant
entry_points = int(get_arg("--t", "2"))            # entry points opened at ingestion, hierarchical only
if router not in ("global", "hierarchical"):
    raise SystemExit("--router must be global (proposed) or hierarchical (variant)")
if arm not in ("eff", "nbc"):
    raise SystemExit("--arm must be eff (proposed) or nbc (legacy)")


def legacy_mask(cluster_accumulator_matrix, doc_count_tensor, M, Nstable):
    """Same signature as the proposed mask; M and Nstable are deliberately discarded."""
    return NBC_health_func.batch_NBC_mask_creation(cluster_accumulator_matrix, doc_count_tensor, Z)


if arm == "nbc":
    NBC_health_func.batch_eff_mask_creation = legacy_mask      # seen by batch_aggregated_health_cal
    maintenance_func.batch_eff_mask_creation = legacy_mask     # seen by its own two call sites
    print(f"[arm=nbc] mask rebound to the legacy NBC statistic (Z={Z}); maturity guard removed with it")
else:
    print("[arm=eff] proposed effect-size mask (M and Nstable derived from the warm-up set)")

provenance = check_design_provenance()

from src.config import D, secondary_cap, secondary_margin       # noqa: E402
from src.manager import Manager                                  # noqa: E402  (after the rebind)
from src.utils import live_ingestion                             # noqa: E402
from src.utils.bitops import batch_unpacking_bits, single_unpacking_bits   # noqa: E402
from src.utils.distance_func import DCDD_abs                     # noqa: E402
from src.utils.bitops import hamming_weight                      # noqa: E402
from src.utils.live_ingestion import live_ingestion              # noqa: E402
from src.utils.maintenance_func import maintenance_cycle         # noqa: E402
from src.utils.warm_up_func import warm_up_pipeline              # noqa: E402


# ---------------------------------------------------------------- optional hierarchy-coupled ingestion
# The variant of 4.6.4 run on the drift protocol: candidates come from the children of the t nearest
# entry points instead of every base cluster. Identical in every other respect -- same DCDD score, same
# per-cluster threshold, same spawn rule -- and secondary assignment follows the same pruning, as a
# deployable design would. Maintenance recomputes secondaries globally either way.
candidates_scored = {"total": 0, "documents": 0}


def hierarchical_routing(manager, packed_doc_vec, doc_id):
    from scripts.eval_common import active_base_ids as live_ids
    every_active = live_ids(manager)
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

    if entry_centroids.shape[0] == 0:
        candidate_ids = every_active
    else:
        entry_distance = hamming_weight(torch.bitwise_xor(packed_doc_vec, entry_centroids))
        chosen = torch.topk(entry_distance, min(entry_points, entry_centroids.shape[0]),
                            largest=False).indices.tolist()
        live = set(every_active)
        candidate_ids = sorted({c for e in chosen for c in entry_children[e] if c in live})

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

    secondary_pool = sorted(set(candidate_ids) | {primary_cluster_idx}) or [primary_cluster_idx]
    pool_tensor = torch.tensor(secondary_pool, dtype=torch.int32, device=manager.device)
    distance = hamming_weight(torch.bitwise_xor(packed_doc_vec, manager.packed_base_centroid_matrix))
    radius = distance[primary_cluster_idx] * (1 + secondary_margin)
    pool_distance = distance[pool_tensor]
    within = (pool_distance <= radius) & (pool_tensor != primary_cluster_idx)
    secondary_ids, secondary_distance = pool_tensor[within], pool_distance[within]
    take = min(secondary_cap - 1, secondary_ids.numel())
    if take > 0:
        nearest = torch.topk(secondary_distance, take, largest=False).indices
        chosen_secondaries = secondary_ids[nearest]
        manager.secondary_base_idx_tensor[doc_id, :take] = chosen_secondaries.to(
            manager.secondary_base_idx_tensor.device, manager.secondary_base_idx_tensor.dtype)
        for secondary_idx in chosen_secondaries.tolist():
            manager.base_cluster_list[secondary_idx].secondary_doc_ids_list.append(doc_id)


if router == "hierarchical":
    live_ingestion.doc_routing = hierarchical_routing
    print(f"[router=hierarchical] ingestion scores only the children of the {entry_points} nearest "
          f"entry points (the 4.6.4 variant), secondaries pruned to the same set")
else:
    print("[router=global] proposed ingestion: DCDD against every active base cluster")


pseudo = "--pseudo" in sys.argv          # smoke test only: Quora slices as stand-in domains
domains = (load_pseudo_domains(sample=sample or 400) if pseudo
           else load_real_domains(DOMAINS, sample))
packed_stream, _, pos_to_gid, gid_to_pos, bounds = build_stream(domains)
total = packed_stream.shape[0]
warm_count = int(WARMUP_FRAC * (bounds[0][1] - bounds[0][0]))
checkpoints = checkpoint_positions(total, warm_count, bounds)
domain_end_at = {high: domain["name"] for domain, (_, high) in zip(domains, bounds)}
print(f"drift stream {total} docs over {len(domains)} domains | warm-up {warm_count} | "
      f"{len(checkpoints)} checkpoints | budgets {BUDGETS} | commit={provenance['commit']}", flush=True)

torch.manual_seed(seed)
manager = Manager()
stream = packed_stream.to(device)
warm_up_pipeline(manager, stream[:warm_count])
maintenance_cycle(manager)
assert_int16_accumulator(manager)
ingested = warm_count


# ---------------------------------------------------------------- ingestion-time cluster spawning
# A document spawns a new base cluster when it is admitted by none of the existing clusters. Counting
# those spawns directly gives a rate that is comparable at every checkpoint; the super-less count is not,
# because checkpoints sit different distances after the last maintenance cycle (801 documents at the
# regular ones, about 3,800 and 4,000 at the two domain ends).
spawn_count = {"n": 0}
real_spawn_base_cluster = Manager.spawn_base_cluster


def counting_spawn_base_cluster(self, packed_doc_bi_hv, doc_id, parent_id=None):
    # Every call site is a routing decision that found no cluster willing to admit the document, whether
    # it came from the stream or from orphan re-routing inside a maintenance cycle. Both arms are counted
    # the same way, so the comparison holds; the rate is not purely a stream-side quantity.
    if parent_id is None:
        spawn_count["n"] += 1
    return real_spawn_base_cluster(self, packed_doc_bi_hv, doc_id, parent_id)


Manager.spawn_base_cluster = counting_spawn_base_cluster


def present_domains(present):
    return [index for index, (low, _) in enumerate(bounds) if low < present]


def measure(present, with_neighbours):
    """Every metric at every budget, on the natural state left by streaming."""
    context = route_context(manager)
    runs = {budget: {} for budget in BUDGETS}
    qrels_seen = {}
    per_domain = {budget: [] for budget in BUDGETS}

    for domain_index in present_domains(present):
        domain = domains[domain_index]
        domain_runs = {budget: {} for budget in BUDGETS}
        for query_index, query_vector in enumerate(domain["pq"].to(device)):
            query_id = domain["qgid"][query_index]
            answerable_from = domain["answer_from"][query_id]
            if answerable_from < 0 or answerable_from >= present:     # FAIR: not yet answerable
                continue
            qrels_seen[query_id] = domain["qrels"][query_id]
            pools = route_open_budgets(manager, context, query_vector, K_OPEN, BUDGETS, USE_SECONDARIES)
            for budget, pool in pools.items():
                pool_tensor = torch.tensor(list(pool), dtype=torch.int64, device=device)
                distance = hamming_weight(torch.bitwise_xor(query_vector,
                                                            manager.global_packed_doc_matrix[pool_tensor]))
                sorted_distance, sorted_index = torch.sort(distance)
                ranked = {pos_to_gid[p]: -float(d) for p, d in
                          zip(pool_tensor[sorted_index][:TOP_K].tolist(), sorted_distance[:TOP_K].tolist())}
                domain_runs[budget][query_id] = ranked
                runs[budget][query_id] = ranked
        for budget in BUDGETS:
            if domain_runs[budget]:
                per_domain[budget].append(score_run(domain_runs[budget], domain["qrels"])[0])
            else:
                per_domain[budget].append(None)

    whole = {budget: (score_run(runs[budget], qrels_seen)[0] if runs[budget] else None)
             for budget in BUDGETS}

    live_ids = [document_id for b in active_base_ids(manager)
                for document_id in manager.base_cluster_list[b].doc_ids_list]
    sampler = random.Random(7 + seed)
    self_probe = sampler.sample(live_ids, min(SELF_MISS_PROBE, len(live_ids)))
    self_miss = {budget: 0 for budget in BUDGETS}
    for document_id in self_probe:
        pools = route_open_budgets(manager, context, manager.global_packed_doc_matrix[document_id],
                                   K_OPEN, BUDGETS, USE_SECONDARIES)
        for budget, pool in pools.items():
            self_miss[budget] += document_id not in pool
    self_miss = {budget: count / max(len(self_probe), 1) for budget, count in self_miss.items()}

    neighbour_recall = None
    if with_neighbours:
        neighbour_probe = sampler.sample(live_ids, min(NEIGHBOUR_PROBE, len(live_ids)))
        truth = true_neighbours(manager, neighbour_probe)
        hits = {budget: 0 for budget in BUDGETS}
        total_neighbours = 0
        for document_id in neighbour_probe:
            total_neighbours += len(truth[document_id])
            pools = route_open_budgets(manager, context, manager.global_packed_doc_matrix[document_id],
                                       K_OPEN, BUDGETS, USE_SECONDARIES)
            for budget, pool in pools.items():
                hits[budget] += len(truth[document_id] & pool)
        neighbour_recall = {budget: count / max(total_neighbours, 1) for budget, count in hits.items()}

    return {"per_domain": per_domain, "whole": whole, "self_miss": self_miss,
            "neighbour_recall": neighbour_recall,
            "base_clusters": len(active_base_ids(manager)),
            "superclusters": len(manager.top_down_map),
            "super_less": len(manager.super_less_base_cluster),
            "largest": max((len(manager.base_cluster_list[b].doc_ids_list)
                            for b in active_base_ids(manager)), default=0)}


results = []
previous_present = warm_count
spawn_count["n"] = 0
for present in checkpoints:
    if present > ingested:
        live_ingestion(manager, stream[ingested:present])
        ingested = present
    interval = max(present - previous_present, 1)
    row = measure(present, with_neighbours=present in domain_end_at)
    row["present"] = present
    row["spawns"] = spawn_count["n"]
    row["candidates_scored"] = (candidates_scored["total"] / candidates_scored["documents"]
                                if candidates_scored["documents"] else None)
    candidates_scored["total"] = candidates_scored["documents"] = 0
    row["spawn_rate_per_1000"] = spawn_count["n"] * 1000.0 / interval
    spawn_count["n"] = 0
    previous_present = present
    row["domain_end"] = domain_end_at.get(present)
    results.append(row)

    newest = present_domains(present)[-1]
    print(f"[{present}/{total}] clusters={row['base_clusters']} supers={row['superclusters']} "
          f"super-less={row['super_less']} spawns/1k={row['spawn_rate_per_1000']:.1f} "
          f"largest={row['largest']}"
          + (f"  <- end of {row['domain_end']}" if row["domain_end"] else ""), flush=True)
    print(f"      {'budget':>7} | {'whole nDCG':>10} | {'newest domain':>13} | {'self-miss':>9}"
          + (f" | {'10-NN recall':>12}" if row["neighbour_recall"] else ""))
    for budget in BUDGETS:
        newest_score = row["per_domain"][budget][newest]
        line = (f"      {budget:>7} | "
                f"{(('%.3f' % row['whole'][budget]) if row['whole'][budget] is not None else '-'):>10} | "
                f"{(('%.3f' % newest_score) if newest_score is not None else '-'):>13} | "
                f"{row['self_miss'][budget]:>8.1%}")
        if row["neighbour_recall"]:
            line += f" | {row['neighbour_recall'][budget]:>11.1%}"
        print(line, flush=True)

os.makedirs("bench_tmp", exist_ok=True)
suffix = ("_pseudo" if pseudo else "") + ("" if router == "global" else f"_hier_t{entry_points}")
path = f"bench_tmp/ablation_mask_drift_{arm}_s{seed}{suffix}.json"
json.dump({"ablation": "mask_drift", "arm": arm, "router": router,
           "entry_points": entry_points if router == "hierarchical" else None, "seed": seed, "provenance": provenance,
           "budgets": BUDGETS, "domains": [d["name"] for d in domains],
           "checkpoints": results}, open(path, "w"), indent=1, default=str)
print(f"\nsaved -> {path}")
