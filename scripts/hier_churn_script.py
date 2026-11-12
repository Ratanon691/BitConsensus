"""
Bonus variant, DELETION / CHURN RESILIENCE (the Section 4.4 experiment, Figures 4.3-4.5 and
Tables 4.5-4.6) on the HIERARCHICAL ingestion path.

Runs scripts/churn_bitconsensus_script.py -- the script that produced the churn results -- verbatim,
with ingestion_mode = 1 set before any Manager is built. That covers all three indexes the
experiment constructs: the base index, the churned index, and the fresh-rebuild control. Building
the control the same way is what keeps the ossification test honest -- it is a rebuild of the SAME
system on the surviving documents, not a different one.

The churn model, the pinning of judged documents, the shuffle, the flat maintenance cadence, the
before/after-cycle probes and the SOFT K=3 / 5,000-budget read are all the original script's.

RUN THE CONTROL ARM FIRST. --mode=exhaustive runs the same script through the same wrapper with
nothing patched; its numbers must match the Chapter 4 run exactly at the same seed and device.

usage (same flags as the Chapter 4 script, plus --t and --mode):
  python -m scripts.hier_churn_script --mode=exhaustive --seed=0 \
     --data=cqa:dataset/cqadupstack/android,dataset/cqadupstack/english,dataset/cqadupstack/gaming \
     --n=100000 --base=40000 --rounds=40 --churn=10000
  python -m scripts.hier_churn_script --t=2 --seed=0 \
     --data=cqa:dataset/cqadupstack/android,dataset/cqadupstack/english,dataset/cqadupstack/gaming \
     --n=100000 --base=40000 --rounds=40 --churn=10000
  # the maintenance on/off ablation arm of 4.4, on this ingestion path:
  #   ... --no-maintenance=1
  # local smoke (no qrels):
  python -m scripts.hier_churn_script --t=2 --data=agnews --n=6000 --base=3000 --rounds=3 --churn=1500

Everything lands in bench_tmp/hier_t<t>/; the exhaustive results are put back untouched. Render the
figure with  python -m scripts.plot_churn_curve bench_tmp/hier_t<t>/churn_curve_data_<tag>.json
"""
from scripts.hier_variant_common import (baseline_for, confirm_mode, forwarded_flags, get_arg,
                                         missing_baseline_note, print_comparison, print_control_verdict,
                                         read_json, run_chapter4_script, select_ingestion_mode,
                                         selected_mode)

mode = selected_mode()
entry_points = int(get_arg("--t", "2"))
seed = int(get_arg("--seed", "0"))
data_spec = get_arg("--data", "agnews")
no_maintenance = int(get_arg("--no-maintenance", "0"))
use_secondaries = int(get_arg("--hard", "0")) == 0

# the run tag is rebuilt exactly as churn_bitconsensus_script builds it, so the wrapper looks for
# the same files the script writes
dataset_name = "" if data_spec.startswith("cqa:") else "_" + data_spec.rstrip("/").split("/")[-1]
run_tag = f"s{seed}" + ("_nomaint" if no_maintenance else "") + ("" if use_secondaries else "_hard") + dataset_name

destination = select_ingestion_mode(mode, entry_points)
result_name = f"churn_analysis_{run_tag}.json"
chapter4_path = f"bench_tmp/{result_name}"

namespace = run_chapter4_script(
    "scripts.churn_bitconsensus_script",
    forwarded_flags({"--t", "--mode"}),
    output_patterns=[chapter4_path,
                     f"bench_tmp/churn_structure_{run_tag}_*.pt",
                     f"bench_tmp/churn_structure_{run_tag}_idmap.json",
                     f"churn_curve_data_{run_tag}.json"],
    destination=destination)
confirm_mode(mode, namespace)

hierarchical = read_json(f"{destination}/{result_name}")
baseline_path, baseline_label = baseline_for(mode, result_name, chapter4_path)
exhaustive = read_json(baseline_path)
this_label = "hierarchical" if mode == "hierarchical" else "control"
if hierarchical is None:
    raise SystemExit("the run produced no analysis file to compare")
if exhaustive is None:
    missing_baseline_note(baseline_path)
else:
    def rows_by_tag(payload):
        return {row["tag"]: row for row in (payload.get("rows") or [])}

    exhaustive_rows, hierarchical_rows = rows_by_tag(exhaustive), rows_by_tag(hierarchical)
    all_differing = []
    for tag in hierarchical_rows:
        if tag not in exhaustive_rows:
            continue
        left, right = exhaustive_rows[tag], hierarchical_rows[tag]

        def pair(key, spec):
            return (key, left.get(key), right.get(key), spec)

        def structural(key, spec):
            return (key, (left.get("structural") or {}).get(key),
                    (right.get("structural") or {}).get(key), spec)

        differing = print_comparison(
            f"CHURN (Section 4.4) | {tag} | seed {seed} | "
            + (f"{baseline_label} vs hierarchical t={entry_points}" if mode == "hierarchical"
               else f"{baseline_label} vs exhaustive control"),
            [pair("ndcg", ".4f"), pair("recall", ".4f"), pair("mrr", ".4f"),
             pair("ceiling", ".4f"), pair("self_miss", ".4f"),
             pair("base", "d"), pair("supers", "d"), pair("super_less", "d"),
             pair("giant", "d"),
             structural("capture", ".4f"), structural("coloc", ".4f"),
             structural("sil_margin", "+.4f")],
            baseline_label=baseline_label, this_label=this_label)
        all_differing.extend(f"{tag}:{metric}" for metric in differing)

    if mode == "exhaustive":
        print_control_verdict(all_differing)

    # the ossification test itself: churned against its own fresh rebuild, within each arm
    def gap(payload):
        tagged = rows_by_tag(payload)
        churned = tagged.get("churned") or tagged.get("churned (no maint.)")
        fresh = tagged.get("fresh rebuild")
        if not churned or not fresh or churned.get("ndcg") is None or fresh.get("ndcg") is None:
            return None
        return churned["ndcg"] - fresh["ndcg"]

    exhaustive_gap, hierarchical_gap = gap(exhaustive), gap(hierarchical)
    if exhaustive_gap is not None and hierarchical_gap is not None:
        print(f"\n  ossification test (churned nDCG@10 minus its own fresh rebuild -- the closer to 0, "
              f"the less the index ossified):")
        print(f"    exhaustive {exhaustive_gap:+.4f}   hierarchical {hierarchical_gap:+.4f}   "
              f"({hierarchical_gap - exhaustive_gap:+.4f})")
        print(f"  each arm is compared against a rebuild built on its OWN ingestion path, so this is "
              f"a like-for-like test of the variant, not a comparison to the chapter's rebuild.")

    per_round_exhaustive = exhaustive.get("per_round") or []
    per_round_hierarchical = hierarchical.get("per_round") or []
    paired = [(a, b) for a, b in zip(per_round_exhaustive, per_round_hierarchical)
              if a.get("ndcg") is not None and b.get("ndcg") is not None]
    if paired:
        deltas = [b["ndcg"] - a["ndcg"] for a, b in paired]
        miss_deltas = [b["self_miss"] - a["self_miss"] for a, b in paired
                       if a.get("self_miss") is not None and b.get("self_miss") is not None]
        print(f"\n  across {len(paired)} churn rounds: mean nDCG@10 delta {sum(deltas)/len(deltas):+.4f} "
              f"(min {min(deltas):+.3f}, max {max(deltas):+.3f})"
              + (f" | mean self-miss delta {sum(miss_deltas)/len(miss_deltas):+.4f}" if miss_deltas else ""))
print("\ndone.")
