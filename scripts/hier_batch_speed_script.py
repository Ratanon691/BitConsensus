"""
Bonus variant, QUERY BATCHING (the Section 4.5.2 sweep, Table 4.10) on the HIERARCHICAL ingestion
path.

Runs scripts/batch_retrieval_speed_script.py verbatim, with ingestion_mode = 1 set before the
Manager is built. The read path is identical in both arms, so this sweep is not expected to move;
it is here so the variant's efficiency section rests on its own measurement rather than on
Table 4.10 by assumption. What can legitimately differ is the gathered block and the documents
scanned per query, since those follow the cluster sizes the ingestion path produced.

usage (same flags as the Chapter 4 script, plus --t and --mode; run the control arm first):
  python -m scripts.hier_batch_speed_script --mode=exhaustive --seed=0 --n=100000 \
     --data=cqa:dataset/cqadupstack/android,dataset/cqadupstack/english,dataset/cqadupstack/gaming
  python -m scripts.hier_batch_speed_script --t=2 --seed=0 --n=100000 --data=cqa:...
  CUDA_VISIBLE_DEVICES= python -m scripts.hier_batch_speed_script --t=2 --seed=0 --n=100000 --threads=8 ...

Use --repeats=3 on a shared host: the script then reports the median pass, which is what Table 4.10
needs to be read against.
"""
import torch

from src.config import device
from scripts.hier_variant_common import (baseline_for, confirm_mode, forwarded_flags, get_arg,
                                         missing_baseline_note, read_json, run_chapter4_script,
                                         select_ingestion_mode, selected_mode)

mode = selected_mode()
entry_points = int(get_arg("--t", "2"))
seed = int(get_arg("--seed", "0"))
device_tag = device.type + (("-" + torch.cuda.get_device_name(0).replace(" ", "_"))
                            if device.type == "cuda" else "")
result_name = f"batch_retrieval_{device_tag}_s{seed}.json"
chapter4_path = f"bench_tmp/{result_name}"

destination = select_ingestion_mode(mode, entry_points)

namespace = run_chapter4_script(
    "scripts.batch_retrieval_speed_script",
    forwarded_flags({"--t", "--mode"}),
    output_patterns=[chapter4_path],
    destination=destination)
confirm_mode(mode, namespace)

hierarchical = read_json(f"{destination}/{result_name}")
baseline_path, baseline_label = baseline_for(mode, result_name, chapter4_path)
exhaustive = read_json(baseline_path)
this_label = "hier" if mode == "hierarchical" else "ctrl"
if hierarchical is None:
    raise SystemExit("the run produced no result file to compare")
if exhaustive is None:
    missing_baseline_note(baseline_path)
else:
    print(f"\n================ QUERY BATCHING (Table 4.10) | {exhaustive.get('device')} | seed {seed} | "
          f"{baseline_label} vs " + (f"hierarchical t={entry_points}" if mode == "hierarchical"
                                     else "exhaustive control") + " ================")
    header = (f"  {'batch':>6} | {'ms/q (base)':>11} | {'ms/q (' + this_label + ')':>12} | {'q/s (base)':>10} | "
              f"{'q/s (' + this_label + ')':>11} | {'scanned':>19} | {'peak MB':>19}")
    print(header)
    print("  " + "-" * (len(header) - 2))
    exhaustive_results = exhaustive.get("results") or {}
    hierarchical_results = hierarchical.get("results") or {}
    for batch_size in sorted(hierarchical_results, key=lambda value: int(value)):
        right = hierarchical_results[batch_size]
        left = exhaustive_results.get(batch_size)
        if left is None:
            continue

        def both(key, spec):
            return (f"{format(left.get(key), spec)}/{format(right.get(key), spec)}"
                    if left.get(key) is not None and right.get(key) is not None else "-")

        print(f"  {batch_size:>6} | {left['ms_per_query']:>11.2f} | {right['ms_per_query']:>12.2f} | "
              f"{left['queries_per_second']:>10.0f} | {right['queries_per_second']:>11.0f} | "
              f"{both('scanned_docs_per_query', '.0f'):>19} | {both('peak_allocated_mb', '.0f'):>19}")
    print(f"\n  timings on a shared host drift by a few percent between runs, so read only larger "
          f"differences; the read path is byte-identical between the arms.")
print("\ndone.")
