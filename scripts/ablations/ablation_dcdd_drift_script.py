"""
Ablation (Chapter 4.6): the DCDD routing function under CONCEPT DRIFT -- alpha-weighted semantic
gating against plain normalised Hamming.

Why a drift arm exists at all. The static ablation compares the two routers on a single-distribution
corpus and at checkpoints taken immediately after a maintenance cycle, so every reading is of a
settled structure built from documents that all resemble one another. In that regime a cluster's
semantic signature adds little: whichever cluster wins a routing contest, the document lands among
near-duplicates either way. Drift is the regime where the signature should matter, because a document
from a genuinely new topic has to be told apart from established clusters whose centroids are close
to it in raw Hamming terms but semantically unrelated. This script tests whether consulting the mask
changes placement when the distribution actually shifts -- the same question §4.6.1 asked of the mask,
asked of the routing function.

  arm=dcdd      (proposed)  DCDD = alpha * masked semantic distance + (1 - alpha) * normalised Hamming
  arm=geometric (ablation)  the same expression with alpha forced to 0

Only the ROUTING score changes. The mask is still built, health and semantic strength are still
computed from it, split and merge decisions still consult it, and the hierarchy is derived the same
way. Retrieval is unaffected in both arms: Section 3.7 ranks entry points, base clusters and documents
by Hamming distance alone, so any difference measured here is a difference in PLACEMENT.

Protocol: identical to the Chapter 4.3 drift experiment (android -> english -> gaming, production
live_ingestion at the flat epoch_threshold interval, NATURAL state at every checkpoint -- no forced
maintenance before measuring), reusing that script's domain loading and checkpoints, so this is
directly comparable with 4.3 and with the mask drift ablation. No FAISS baselines: those already
exist in 4.3, and the comparison here is between the two routers.

At every checkpoint, at the operating budget of 5,000 documents (--budgets sweeps others):
    per-domain fair nDCG@10   a query is scored only once all of its relevant documents have arrived
    self-miss                 can a document be reached by its own vector
    spawn rate                documents admitted by no existing cluster, per 1,000 ingested
At every DOMAIN END additionally:
    true-10-NN recall         of the 10 documents that should have been co-located with a document,
                              how many does routing by that document's own vector reach

The number to watch is the NEWEST domain at a tight budget, and the spawn rate across a domain onset:
if the semantic term earns its place, it should be where an arriving topic must be separated from
established clusters that are merely close in raw Hamming distance.

src/ is NEVER modified. The ablation arm rebinds `DCDD_abs` in every module namespace holding a
reference to it, exactly as the static DCDD ablation does. `norm_mask_dist_cal`, which MH_split uses
to partition a cluster's documents between two anchors, is deliberately left alone -- that is a split
mechanism, not a routing function.

usage:
  python -m scripts.ablations.ablation_dcdd_drift_script --arm=dcdd --seed=0
  python -m scripts.ablations.ablation_dcdd_drift_script --arm=geometric --seed=0
  python -m scripts.ablations.ablation_dcdd_drift_script --arm=dcdd --pseudo --sample=400   # local smoke test
"""
import json
import os
import random
import sys

import torch

from src.config import D, device
from src.utils import distance_func, live_ingestion as live_ingestion_module, maintenance_func, retriever
from scripts.provenance import check_design_provenance, assert_int16_accumulator
from scripts.eval_common import (active_base_ids, route_context, route_open_budgets, score_run,
                                 true_neighbours)
from scripts.drift_curve_script import (DOMAINS, WARMUP_FRAC, K_OPEN, TOP_K, USE_SECONDARIES,
                                        build_stream, checkpoint_positions, load_pseudo_domains,
                                        load_real_domains)

SELF_MISS_PROBE = 1000
NEIGHBOUR_PROBE = 1000


def get_arg(flag, default=None):
    for index, argument in enumerate(sys.argv):
        if argument.startswith(flag + "="):
            return argument.split("=", 1)[1]
        if argument == flag and index + 1 < len(sys.argv):
            return sys.argv[index + 1]
    return default


arm = get_arg("--arm", "dcdd")
seed = int(get_arg("--seed", "0"))
sample = int(get_arg("--sample", "0"))
# the operating point alone by default; pass a comma list to sweep (e.g. --budgets=500,1000,2000,5000)
BUDGETS = [int(budget) for budget in get_arg("--budgets", "5000").split(",")]
if arm not in ("dcdd", "geometric"):
    raise SystemExit("--arm must be dcdd (proposed) or geometric (ablation)")


def geometric_only(manager, unpacked_doc_vec, unpacked_centroid_matrix, mask_matrix, dimensions=D):
    """DCDD with alpha pinned to 0: the normalised Hamming term alone. Same signature and same return
    shape as DCDD_abs, so every call site is unaffected apart from the value it receives."""
    xor_result = torch.bitwise_xor(unpacked_doc_vec, unpacked_centroid_matrix)
    return torch.sum(xor_result, dim=1) * (1.0 / dimensions)


if arm == "geometric":
    for module in (distance_func, live_ingestion_module, maintenance_func, retriever):
        module.DCDD_abs = geometric_only
    print("[arm=geometric] routing rebound to normalised Hamming (alpha = 0); the mask is still built "
          "and still drives health, splits and merges")
else:
    print("[arm=dcdd] proposed routing: alpha-weighted semantic gating over the cluster's mask")

provenance = check_design_provenance()

from src.manager import Manager                                  # noqa: E402  (after the rebind)
from src.utils.bitops import hamming_weight                      # noqa: E402
from src.utils.live_ingestion import live_ingestion              # noqa: E402
from src.utils.maintenance_func import maintenance_cycle         # noqa: E402
from src.utils.warm_up_func import warm_up_pipeline              # noqa: E402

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
# A document spawns a new base cluster when it is admitted by none of the existing clusters -- the
# direct signal that routing could not place it. Counting spawns gives a rate comparable at every
# checkpoint; the super-less count is not, because checkpoints sit different distances after the last
# maintenance cycle (801 documents at the regular ones, about 3,800 and 4,000 at the two domain ends).
spawn_count = {"n": 0}
real_spawn_base_cluster = Manager.spawn_base_cluster


def counting_spawn_base_cluster(self, packed_doc_bi_hv, doc_id, parent_id=None):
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

    # Unsorted, matching scripts/ablation_mask_drift_script line for line. That script's eff arm IS
    # the dcdd arm of this ablation -- proposed mask, proposed routing, same seed and stream -- so it
    # serves as the reference here, and the measurement code must be identical to it. The probe sample
    # still differs slightly between arms because cluster order does; with 1,000 probes both are
    # unbiased estimates of the same quantity.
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


# ---------------------------------------------------------------- maintenance cycle audit
# Two questions the per-checkpoint rows cannot answer on their own: how far after a cycle each
# checkpoint actually sits, and whether a cycle ever ends with base clusters still outside the
# hierarchy. live_ingestion resolves maintenance_cycle from its module globals at call time, so
# rebinding the attribute intercepts every natural cycle. The warm-up cycle above is called
# through this script's own import and is deliberately not counted.
cycle_log = []
original_maintenance_cycle = live_ingestion_module.maintenance_cycle


def maintenance_cycle_with_audit(target_manager):
    result = original_maintenance_cycle(target_manager)
    cycle_log.append({"at_document": int(target_manager.global_doc_count),
                      "super_less_after": len(target_manager.super_less_base_cluster),
                      "superclusters_after": len(target_manager.top_down_map),
                      "base_clusters_after": len(active_base_ids(target_manager))})
    return result


live_ingestion_module.maintenance_cycle = maintenance_cycle_with_audit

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
    row["spawn_rate_per_1000"] = spawn_count["n"] * 1000.0 / interval
    spawn_count["n"] = 0
    previous_present = present
    # where this checkpoint sits inside the maintenance interval
    row["insertions_since_maintenance"] = int(manager.doc_insertion)
    row["cycles_so_far"] = len(cycle_log)
    row["last_cycle_at"] = cycle_log[-1]["at_document"] if cycle_log else None
    row["super_less_after_last_cycle"] = cycle_log[-1]["super_less_after"] if cycle_log else None
    row["domain_end"] = domain_end_at.get(present)
    results.append(row)

    newest = present_domains(present)[-1]
    print(f"[{present}/{total}] clusters={row['base_clusters']} supers={row['superclusters']} "
          f"super-less={row['super_less']} spawns/1k={row['spawn_rate_per_1000']:.1f} "
          f"largest={row['largest']} | cycles={row['cycles_so_far']} "
          f"+{row['insertions_since_maintenance']} since last (left "
          f"{row['super_less_after_last_cycle']} super-less)"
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
suffix = "_pseudo" if pseudo else ""
path = f"bench_tmp/ablation_dcdd_drift_{arm}_s{seed}{suffix}.json"
json.dump({"ablation": "dcdd_drift", "arm": arm, "seed": seed, "provenance": provenance,
           "budgets": BUDGETS, "domains": [d["name"] for d in domains],
           "checkpoints": results, "maintenance_cycles": cycle_log}, open(path, "w"),
          indent=1, default=str)
print(f"\nsaved -> {path}")

left_behind = [c for c in cycle_log if c["super_less_after"] > 0]
print(f"maintenance cycles: {len(cycle_log)} | cycles ending with clusters still outside the "
      f"hierarchy: {len(left_behind)}")
if cycle_log:
    positions = [c["at_document"] for c in cycle_log]
    gaps = [b - a for a, b in zip(positions, positions[1:])]
    print(f"  fired at: {positions}")
    print(f"  gaps between cycles: {sorted(set(gaps))}")
if left_behind:
    print(f"  left behind: {[(c['at_document'], c['super_less_after']) for c in left_behind]}")
