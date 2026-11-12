"""
Bonus variant, STATIC EVALUATION (the Section 4.2 experiment, Table 4.3) on the HIERARCHICAL
ingestion path.

Runs scripts/e33_redesign_eval_script.py -- the script that produced Table 4.3 -- verbatim, with
one attribute changed before the Manager is built: ingestion_mode = 1. The build protocol
(warm-up on the first 40%, one maintenance_cycle, then the flat epoch_threshold stream with no
forced settle), the retrieval path (K=3 entry points, SOFT primary+secondary pooling, 5,000-document
budget), the metrics, the self-miss sample at seed 42 and the db-FPA seeding are all the original
script's, untouched.

Its result file is written to bench_tmp/hier_t<t>/static_s<seed>.json and the exhaustive
bench_tmp/static_s<seed>.json is left exactly as it was; if it is present, the two are printed
side by side.

RUN THE CONTROL ARM FIRST. --mode=exhaustive runs the same script through the same wrapper with
nothing patched: its numbers must match the Chapter 4 run exactly at the same seed and device. That
is what proves the wrapper is transparent, so the hierarchical delta can be read as a real effect.

usage (same flags as the Chapter 4 script, plus --t and --mode):
  python -m scripts.hier_static_script --mode=exhaustive --seed=0 --n=100000 \
     --data=cqa:dataset/cqadupstack/android,dataset/cqadupstack/english,dataset/cqadupstack/gaming
  python -m scripts.hier_static_script --t=2 --seed=0 --n=100000 --data=cqa:...
  # local smoke, no qrels:
  python -m scripts.hier_static_script --t=2 --data=agnews --n=8000
run seeds 0, 1 and 2 for the mean +/- std, exactly as Table 4.3 does.
"""
from scripts.hier_variant_common import (at_key, baseline_for, confirm_mode, forwarded_flags, get_arg,
                                         missing_baseline_note, print_comparison, print_control_verdict,
                                         read_json, run_chapter4_script, select_ingestion_mode,
                                         selected_mode)

mode = selected_mode()
entry_points = int(get_arg("--t", "2"))
seed = int(get_arg("--seed", "0"))
open_supers = int(get_arg("--open-supers", "3").split(",")[0])

destination = select_ingestion_mode(mode, entry_points)
result_name = f"static_s{seed}.json"
chapter4_path = f"bench_tmp/{result_name}"

namespace = run_chapter4_script(
    "scripts.e33_redesign_eval_script",
    forwarded_flags({"--t", "--mode"}),
    output_patterns=[chapter4_path],
    destination=destination)
confirm_mode(mode, namespace)

this_run = read_json(f"{destination}/{result_name}")
baseline_path, baseline_label = baseline_for(mode, result_name, chapter4_path)
exhaustive = read_json(baseline_path)
hierarchical = this_run
if hierarchical is None:
    raise SystemExit("the run produced no result file to compare")
if exhaustive is None:
    missing_baseline_note(baseline_path)
else:
    def structure(payload, key):
        return (payload.get("structure") or {}).get(key)

    def ingestion(payload, key):
        return (payload.get("ingestion") or {}).get(key)

    def quality(payload, key):
        soft = (at_key(payload.get("quality") or {}, open_supers) or {}).get("soft") or {}
        return soft.get(key)

    def reachability(payload, key):
        return (at_key(payload.get("self_miss") or {}, open_supers) or {}).get(key)

    def query_less(payload, key):
        return (payload.get("query_less") or {}).get(key)

    differing = print_comparison(
        f"STATIC (Section 4.2) | seed {seed} | K={open_supers} | "
        + (f"{baseline_label} vs hierarchical t={entry_points}" if mode == "hierarchical"
           else f"{baseline_label} vs exhaustive control"),
        [("nDCG@10 (SOFT)", quality(exhaustive, "ndcg"), quality(hierarchical, "ndcg"), ".4f"),
         ("Recall@100 (SOFT)", quality(exhaustive, "recall"), quality(hierarchical, "recall"), ".4f"),
         ("MRR@10 (SOFT)", quality(exhaustive, "mrr"), quality(hierarchical, "mrr"), ".4f"),
         ("% of exhaustive ceiling", quality(exhaustive, "percent_of_ceiling"),
          quality(hierarchical, "percent_of_ceiling"), ".4f"),
         ("documents scanned / query", quality(exhaustive, "scanned_per_query"),
          quality(hierarchical, "scanned_per_query"), ".0f"),
         ("self-miss (SOFT)", reachability(exhaustive, "soft"), reachability(hierarchical, "soft"), ".4f"),
         ("base clusters", structure(exhaustive, "base_clusters"), structure(hierarchical, "base_clusters"), "d"),
         ("superclusters", structure(exhaustive, "superclusters"), structure(hierarchical, "superclusters"), "d"),
         ("super-less clusters", structure(exhaustive, "super_less"), structure(hierarchical, "super_less"), "d"),
         ("largest cluster", structure(exhaustive, "largest_cluster"), structure(hierarchical, "largest_cluster"), "d"),
         ("median cluster", structure(exhaustive, "median_cluster"), structure(hierarchical, "median_cluster"), "d"),
         ("neighbour-capture@10", query_less(exhaustive, "capture"), query_less(hierarchical, "capture"), ".4f"),
         ("relevant-pair co-location", query_less(exhaustive, "coloc"), query_less(hierarchical, "coloc"), ".4f"),
         ("silhouette margin", query_less(exhaustive, "silhouette_margin"),
          query_less(hierarchical, "silhouette_margin"), "+.4f"),
         ("routing ms / document", ingestion(exhaustive, "routing_ms_mean"),
          ingestion(hierarchical, "routing_ms_mean"), ".2f"),
         ("routing ms, first 10% of stream", ingestion(exhaustive, "routing_ms_first10"),
          ingestion(hierarchical, "routing_ms_first10"), ".2f"),
         ("routing ms, last 10% of stream", ingestion(exhaustive, "routing_ms_last10"),
          ingestion(hierarchical, "routing_ms_last10"), ".2f"),
         ("maintenance cycles", ingestion(exhaustive, "maintenance_cycles"),
          ingestion(hierarchical, "maintenance_cycles"), "d"),
         ("maintenance ms / cycle", ingestion(exhaustive, "maintenance_ms_mean"),
          ingestion(hierarchical, "maintenance_ms_mean"), ".0f")],
        baseline_label=baseline_label,
        this_label="hierarchical" if mode == "hierarchical" else "control")

    if mode == "exhaustive":
        timing_metrics = {"routing ms / document", "routing ms, first 10% of stream",
                          "routing ms, last 10% of stream", "maintenance ms / cycle"}
        print_control_verdict([metric for metric in differing if metric not in timing_metrics])

    ceiling_exhaustive = (exhaustive.get("ceiling") or {}).get("ndcg")
    ceiling_hierarchical = (hierarchical.get("ceiling") or {}).get("ndcg")
    if ceiling_exhaustive is not None and ceiling_hierarchical is not None:
        agreement = "identical" if abs(ceiling_exhaustive - ceiling_hierarchical) < 1e-9 else "DIFFERENT"
        print(f"\n  sanity: exhaustive binary ceiling {ceiling_exhaustive:.4f} vs {ceiling_hierarchical:.4f} "
              f"({agreement}) -- the ceiling is a property of the corpus, so it must not move")
    print(f"  routing scaling is the point of the variant: first-10% -> last-10% growth over one build.")
print("\ndone.")
