"""
Ablation (Chapter 4.6): effect-size mask vs. the legacy NBC mask.

ONE variable changes between the two arms -- how a cluster's significant dimensions are chosen:

  arm=eff  (proposed)  eff_value = |acc/n - 0.5| * 2 ;  mask = (eff_value >= M) AND (n >= Nstable)
                       size-independent, with a maturity guard: a cluster gets no mask until it
                       holds Nstable documents, so young clusters route on geometry alone.

  arm=nbc  (legacy)    NBC_value = |acc - n/2| * (2/sqrt(n)) ;  mask = (NBC_value >= Z)
                       grows as sqrt(n), so a large cluster masks more dimensions than a small one
                       at the same polarisation -- and it carries NO maturity guard, so a two-document
                       cluster already claims a mask. Removing the guard is inherent to the legacy
                       statistic, not a second knob; the subsection must say so.

Everything downstream is untouched: the mask feeds signal density, semantic strength, aggregated
health, the DCDD alpha and the split/absorption triggers, so the arms differ in routing, maintenance
decisions and final structure -- that is the point of the ablation.

M, Nstable and health_floor are still derived from the warm-up set by derive_M / cal_Ns /
derive_health_floor in BOTH arms. The legacy arm does not re-derive a legacy health floor: keeping the
constants fixed is what makes this a single-variable comparison.

src/ is NEVER modified. The legacy arm is a script-side rebind of `batch_eff_mask_creation` in every
module namespace that holds a reference to it -- NBC_health_func (where batch_aggregated_health_cal
resolves it) and maintenance_func (which imported the name directly, so patching the definition module
alone would miss its two call sites). `derive_M` keeps using batch_NBC_mask_creation on the warm-up
hubs in both arms: that call derives the constant M and is not part of the mask under test.

Beyond the end-state metrics the script reports two things about how the structure got there:
  * a per-cycle trace (largest cluster, clusters still over the split cap, splits performed) -- a
    structure that keeps needing the same correction shows up as splitting that never tapers off;
  * --disable-split, a STRESS regime applied to both arms, which removes the only thing that caps
    cluster growth so the attractor can run uncorrected. Not the operating point; label it as such.

usage:
  python -m scripts.ablations.ablation_mask_script --arm=eff --seed=0 --n=100000 \
     --data=cqa:dataset/cqadupstack/android,dataset/cqadupstack/english,dataset/cqadupstack/gaming
  python -m scripts.ablations.ablation_mask_script --arm=nbc --seed=0 --n=100000 --data=cqa:...
  python -m scripts.ablations.ablation_mask_script --arm=nbc --seed=0 --n=40000 --data=quora     # other corpora
  python -m scripts.ablations.ablation_mask_script --arm=nbc --seed=0 --n=100000 --data=cqa:... --disable-split
run both arms at each of seeds 0, 1, 2; the table reports the mean.
"""
import sys

import torch

from src.config import D, Z, device
from src.utils import NBC_health_func, maintenance_func
from scripts.provenance import check_design_provenance, assert_int16_accumulator
from scripts.eval_common import (build_index, load_corpus_and_queries, measure_budget_sweep, measure_quality,
                                 measure_self_miss, measure_structure, print_budget_sweep, report,
                                 route_context, active_base_ids)


def get_arg(flag, default=None):
    return next((a.split("=", 1)[1] for a in sys.argv if a.startswith(flag + "=")), default)


arm = get_arg("--arm", "eff")
seed = int(get_arg("--seed", "0"))
target_n = int(get_arg("--n", "100000"))
data_spec = get_arg("--data", "agnews")
open_supers = int(get_arg("--open-supers", "3"))
budget_docs = int(get_arg("--budget", "5000"))
if arm not in ("eff", "nbc"):
    raise SystemExit("--arm must be eff (proposed) or nbc (legacy)")

proposed_mask = NBC_health_func.batch_eff_mask_creation


def legacy_mask(cluster_accumulator_matrix, doc_count_tensor, M, Nstable):
    """Same call signature as the proposed mask; M and Nstable are deliberately discarded."""
    return NBC_health_func.batch_NBC_mask_creation(cluster_accumulator_matrix, doc_count_tensor, Z)


if arm == "nbc":
    NBC_health_func.batch_eff_mask_creation = legacy_mask       # seen by batch_aggregated_health_cal
    maintenance_func.batch_eff_mask_creation = legacy_mask      # seen by its own two call sites
    print(f"[arm=nbc] mask rebound to the legacy NBC statistic (Z={Z}); maturity guard removed with it")
else:
    print(f"[arm=eff] proposed effect-size mask (M and Nstable derived from the warm-up set)")

active_mask = legacy_mask if arm == "nbc" else proposed_mask

# ---------------------------------------------------------------- split instrumentation / stress arm
split_counts = {"MH": 0, "MU": 0}
real_MH_split, real_MU_split = maintenance_func.MH_split, maintenance_func.MU_split


def counting_MH_split(manager, cluster_id):
    split_counts["MH"] += 1
    return real_MH_split(manager, cluster_id)


def counting_MU_split(manager, cluster_id):
    split_counts["MU"] += 1
    return real_MU_split(manager, cluster_id)


def disabled_MH_split(manager, cluster_id):
    return None                      # maintenance_cycle treats None as "nothing to recurse into"


def disabled_MU_split(manager, cluster_id):
    return None                      # the degraded cluster is left in place, uncorrected


if "--disable-split" in sys.argv:
    maintenance_func.MH_split, maintenance_func.MU_split = disabled_MH_split, disabled_MU_split
    split_disabled = True
    print("[stress] splitting disabled in BOTH arms: nothing caps cluster growth, so the attractor "
          "runs uncorrected. This is a stress regime, NOT the operating point.")
else:
    maintenance_func.MH_split, maintenance_func.MU_split = counting_MH_split, counting_MU_split
    split_disabled = False


def cycle_record(manager, cycle_number):
    """One row per maintenance cycle: how big the structure's largest cluster is, how many clusters are
    still over the split cap after the cycle, and how much splitting the cycle had to do. A structure
    that keeps needing the same correction shows up here as splits that never taper off."""
    base_ids = active_base_ids(manager)
    sizes = sorted((len(manager.base_cluster_list[b].doc_ids_list) for b in base_ids), reverse=True)
    row = {"cycle": cycle_number, "documents": int(manager.global_doc_count), "clusters": len(base_ids),
           "largest": sizes[0] if sizes else 0,
           "over_split_cap": sum(1 for s in sizes if s >= manager.Nsplit),
           "MH_splits": split_counts["MH"], "MU_splits": split_counts["MU"]}
    split_counts["MH"] = split_counts["MU"] = 0                       # counts are per cycle
    return row


def measure_mask(manager):
    """What the mask actually looks like on the finished index: this is the mechanism the quality
    numbers have to be explained by, so it is measured on the same live clusters."""
    base_ids = torch.tensor(active_base_ids(manager), dtype=torch.int64, device=device)
    accumulators = manager.base_accumulator_matrix[base_ids]
    doc_counts = manager.base_doc_count_tensor[base_ids]
    mask_matrix, significant_bits = active_mask(accumulators, doc_counts, manager.M, manager.Nstable)
    significant_bits = significant_bits.to(torch.float32)
    semantic_strength = NBC_health_func.batch_semantic_strength_cal(
        mask_matrix, accumulators, doc_counts, significant_bits.to(torch.int64))
    density = significant_bits / D
    sizes = doc_counts.to(torch.float32)
    empty = significant_bits == 0
    # the size bias itself: correlation between cluster size and how many dimensions it masks
    if sizes.numel() > 1 and sizes.std() > 0 and significant_bits.std() > 0:
        centred_size = sizes - sizes.mean()
        centred_bits = significant_bits - significant_bits.mean()
        size_correlation = float((centred_size * centred_bits).sum()
                                 / (centred_size.norm() * centred_bits.norm()))
    else:
        size_correlation = float("nan")
    print(f"\n  mask breadth by cluster size (the size-bias made visible; Nstable = {manager.Nstable:.0f}, "
          f"sd_ref = {manager.sd_ref:.3f})")
    print(f"  {'cluster size':>14} | {'clusters':>8} | {'masked bits':>11} | {'density':>7} | "
          f"{'DCDD alpha':>10} | {'no mask':>7}")
    buckets = [(0, 30), (30, 100), (100, 200), (200, 10 ** 9)]
    bucket_rows = []
    for low, high in buckets:
        in_bucket = (sizes >= low) & (sizes < high)
        if not bool(in_bucket.any()):
            continue
        bucket_bits = significant_bits[in_bucket]
        bucket_density = bucket_bits / D
        bucket_alpha = torch.clamp(bucket_density / manager.sd_ref, max=1.0)
        label = f"{low}-{high}" if high < 10 ** 9 else f"{low}+"
        row = {"bucket": label, "clusters": int(in_bucket.sum()),
               "mean_masked_bits": float(bucket_bits.mean()), "mean_density": float(bucket_density.mean()),
               "mean_alpha": float(bucket_alpha.mean()),
               "empty_share": float((bucket_bits == 0).to(torch.float32).mean())}
        bucket_rows.append(row)
        print(f"  {label:>14} | {row['clusters']:>8} | {row['mean_masked_bits']:>11.0f} | "
              f"{row['mean_density']:>7.3f} | {row['mean_alpha']:>10.2f} | {row['empty_share']:>6.1%}")

    return {"_buckets": bucket_rows,
            "mean_significant_bits": f"{significant_bits.mean():.0f} of {D} "
                                     f"(density {density.mean():.3f})",
            "empty_mask_clusters": f"{int(empty.sum())} of {len(base_ids)} "
                                   f"({empty.to(torch.float32).mean():.1%}) route on geometry alone",
            "mean_semantic_strength": f"{semantic_strength.mean():.3f}",
            "mean_health": f"{(density * semantic_strength).mean():.4f} "
                           f"(floor {manager.health_floor:.4f})",
            "size_bias": f"r(cluster size, masked bits) = {size_correlation:+.2f}",
            "constants": f"M={manager.M:.4f} Nstable={manager.Nstable:.1f} "
                         f"{'(unused in this arm)' if arm == 'nbc' else ''}"}


provenance = check_design_provenance()          # aborts if src/ is not the final proposed design
packed_corpus, query_vectors, query_ids, qrels, pos_to_docid = load_corpus_and_queries(data_spec, target_n)
print(f"data={data_spec} | corpus {tuple(packed_corpus.shape)} | device={device} | "
      f"K={open_supers} budget={budget_docs} SOFT | commit={provenance['commit']}")

manager, cost = build_index(packed_corpus, seed, after_cycle=cycle_record)
assert_int16_accumulator(manager)

print(f"\n  structure per maintenance cycle (Nsplit = {manager.Nsplit:.0f})")
print(f"  {'cycle':>5} | {'docs':>7} | {'clusters':>8} | {'routing ms':>10} | {'largest':>7} | "
      f"{'over cap':>8} | {'MH splits':>9} | {'MU splits':>9}")
for row in cost["trace"]:
    routing = row.get("routing_ms_interval")
    print(f"  {row['cycle']:>5} | {row['documents']:>7} | {row['clusters']:>8} | "
          f"{('%.2f' % routing) if routing is not None else '-':>10} | {row['largest']:>7} | "
          f"{row['over_split_cap']:>8} | {row['MH_splits']:>9} | {row['MU_splits']:>9}")
context = route_context(manager)

budgets = [500, 1000, 2000, 5000, 10000]
packed_queries = query_vectors.to(device) if qrels else None

# The same finished index read two ways. SOFT (primary + secondary) is the proposed design; PRIMARY-ONLY
# removes the read-time safety net, so what is left is the quality of the placement the mask produced
# during ingestion. If the arms differ only under primary-only, secondary assignment is compensating for
# the weaker placement rather than the placements being equal.
sweep_rows = measure_budget_sweep(manager, context, open_supers, budgets,
                                  packed_queries, query_ids, qrels, pos_to_docid)
print("\n  SOFT routing: primary + secondary documents (the proposed design)")
print_budget_sweep(sweep_rows)

sweep_rows_primary = measure_budget_sweep(manager, context, open_supers, budgets,
                                          packed_queries, query_ids, qrels, pos_to_docid,
                                          use_secondaries=False)
print("\n  PRIMARY-ONLY routing: secondary assignment disabled at read time (diagnostic, not the "
      "proposed design)")
print_budget_sweep(sweep_rows_primary)

structure = measure_structure(manager)
reachability = measure_self_miss(manager, context, open_supers, budget_docs)
quality = (measure_quality(manager, context, query_vectors.to(device), query_ids, qrels, pos_to_docid,
                           open_supers, budget_docs) if qrels else None)
extra = measure_mask(manager)
extra["_budget_sweep"] = sweep_rows
extra["_budget_sweep_primary_only"] = sweep_rows_primary
extra["primary_only_at_operating_point"] = (
    f"nDCG {sweep_rows_primary[3]['ndcg']:.3f} · self-miss {sweep_rows_primary[3]['self_miss']:.1%} "
    f"· 10-NN recall {sweep_rows_primary[3]['neighbour_recall']:.1%}" if qrels else "n/a")
report("mask", arm + ("_nosplit" if split_disabled else ""), seed,
       structure, reachability, quality, cost, extra=extra)
