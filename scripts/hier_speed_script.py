"""
Bonus variant, SPEED (the Section 4.5.2 experiment, Table 4.9) on the HIERARCHICAL ingestion path.

This is the measurement the variant exists for. Section 4.5.2 closes on the ingestion bottleneck:
routing scores every active base cluster, so per-document routing grows with the cluster count over
a single build (8.48 -> 9.99 ms/doc on the GPU, 21.33 -> 28.04 on the CPU). The hierarchical path
scores only the base clusters under the t nearest entry points, so the first-10% -> last-10% growth
is the number to read off this run.

Runs scripts/speed_benchmark_script.py -- the script that produced Table 4.9 -- verbatim, with
ingestion_mode = 1 set before the Manager is built. Same build protocol, same per-document timing
with device synchronisation around every routing call, same natural maintenance cadence, same
retrieval path.

RUN THE CONTROL ARM FIRST, and here it matters more than anywhere else. --mode=exhaustive runs the
same script through the same wrapper with nothing patched, on the same host in the same session. A
timing measured months apart on a shared host is not a baseline; the control is. The chapter's own
file is only the fallback when no control has been run.

Run the CPU and GPU arms the same way Table 4.9 did (the CPU arm on the same host with the GPU
hidden, PyTorch pinned to 8 threads):
  python -m scripts.hier_speed_script --mode=exhaustive --seed=0 --n=100000 \
     --data=cqa:dataset/cqadupstack/android,dataset/cqadupstack/english,dataset/cqadupstack/gaming
  python -m scripts.hier_speed_script --t=2 --seed=0 --n=100000 --data=cqa:...
  CUDA_VISIBLE_DEVICES= python -m scripts.hier_speed_script --t=2 --seed=0 --n=100000 --threads=8 \
     --data=cqa:...

A timing run has to be the only heavy job on the host, in both arms, or the comparison measures
the host and not the index.
"""
import torch

from src.config import device
from scripts.hier_variant_common import (baseline_for, confirm_mode, forwarded_flags, get_arg,
                                         missing_baseline_note, print_comparison, print_control_verdict,
                                         read_json, run_chapter4_script, select_ingestion_mode,
                                         selected_mode)

mode = selected_mode()
entry_points = int(get_arg("--t", "2"))
seed = int(get_arg("--seed", "0"))
# the result filename is rebuilt exactly as speed_benchmark_script builds it
device_tag = device.type + (("-" + torch.cuda.get_device_name(0).replace(" ", "_"))
                            if device.type == "cuda" else "")
result_name = f"speed_{device_tag}_s{seed}.json"
chapter4_path = f"bench_tmp/{result_name}"

destination = select_ingestion_mode(mode, entry_points)

namespace = run_chapter4_script(
    "scripts.speed_benchmark_script",
    forwarded_flags({"--t", "--mode"}),
    output_patterns=[chapter4_path],
    destination=destination)
confirm_mode(mode, namespace)

hierarchical = read_json(f"{destination}/{result_name}")
baseline_path, baseline_label = baseline_for(mode, result_name, chapter4_path)
exhaustive = read_json(baseline_path)
if hierarchical is None:
    raise SystemExit("the run produced no result file to compare")
if exhaustive is None:
    missing_baseline_note(baseline_path)
else:
    def section(payload, group, key):
        return (payload.get(group) or {}).get(key)

    rows = [("active base clusters", exhaustive.get("active_base_clusters"),
             hierarchical.get("active_base_clusters"), "d"),
            ("routing ms / document (mean)", section(exhaustive, "ingestion", "routing_mean_ms"),
             section(hierarchical, "ingestion", "routing_mean_ms"), ".2f"),
            ("routing ms, P99", section(exhaustive, "ingestion", "routing_p99_ms"),
             section(hierarchical, "ingestion", "routing_p99_ms"), ".2f"),
            ("routing ms, first 10% of stream", section(exhaustive, "ingestion", "routing_first10_ms"),
             section(hierarchical, "ingestion", "routing_first10_ms"), ".2f"),
            ("routing ms, last 10% of stream", section(exhaustive, "ingestion", "routing_last10_ms"),
             section(hierarchical, "ingestion", "routing_last10_ms"), ".2f"),
            ("routing documents / second", section(exhaustive, "ingestion", "routing_docs_per_second"),
             section(hierarchical, "ingestion", "routing_docs_per_second"), ".0f"),
            ("stream documents / second", section(exhaustive, "ingestion",
                                                  "stream_docs_per_second_including_maintenance"),
             section(hierarchical, "ingestion", "stream_docs_per_second_including_maintenance"), ".0f"),
            ("maintenance cycles", section(exhaustive, "maintenance", "cycles"),
             section(hierarchical, "maintenance", "cycles"), "d"),
            ("maintenance seconds / cycle", section(exhaustive, "maintenance", "mean_seconds"),
             section(hierarchical, "maintenance", "mean_seconds"), ".2f"),
            ("maintenance share of stream", section(exhaustive, "maintenance", "share_of_stream"),
             section(hierarchical, "maintenance", "share_of_stream"), ".3f"),
            ("warm-up seconds", section(exhaustive, "build", "warmup_seconds"),
             section(hierarchical, "build", "warmup_seconds"), ".1f"),
            ("stream seconds", section(exhaustive, "build", "stream_seconds"),
             section(hierarchical, "build", "stream_seconds"), ".1f"),
            ("full build seconds", section(exhaustive, "build", "full_build_seconds"),
             section(hierarchical, "build", "full_build_seconds"), ".1f"),
            ("retrieval ms / query", section(exhaustive, "retrieval", "mean_ms"),
             section(hierarchical, "retrieval", "mean_ms"), ".2f"),
            ("retrieval ms, P99", section(exhaustive, "retrieval", "p99_ms"),
             section(hierarchical, "retrieval", "p99_ms"), ".2f"),
            ("queries / second", section(exhaustive, "retrieval", "queries_per_second"),
             section(hierarchical, "retrieval", "queries_per_second"), ".0f"),
            ("documents scanned / query", section(exhaustive, "retrieval", "scanned_docs_per_query"),
             section(hierarchical, "retrieval", "scanned_docs_per_query"), ".0f")]
    differing = print_comparison(
        f"SPEED (Section 4.5.2) | {exhaustive.get('device')} | seed {seed} | "
        + (f"{baseline_label} vs hierarchical t={entry_points}" if mode == "hierarchical"
           else f"{baseline_label} vs exhaustive control"),
        rows, baseline_label=baseline_label,
        this_label="hierarchical" if mode == "hierarchical" else "control")

    if mode == "exhaustive":
        # every row of this experiment except the cluster count IS a timing, and timings drift on a
        # shared host -- so the control verdict here is about the structure the build produced
        print_control_verdict([metric for metric in differing if metric == "active base clusters"])
        print("  (the timing rows are expected to differ run to run; what must match is the structure "
              "the build produced -- same seed, same device, same cluster count)")

    def growth(payload):
        first = section(payload, "ingestion", "routing_first10_ms")
        last = section(payload, "ingestion", "routing_last10_ms")
        return None if not first or not last else last / first

    exhaustive_growth, hierarchical_growth = growth(exhaustive), growth(hierarchical)
    if exhaustive_growth and hierarchical_growth:
        print(f"\n  routing growth over one build (last 10% / first 10%): "
              f"exhaustive {exhaustive_growth:.2f}x   hierarchical {hierarchical_growth:.2f}x")
        print(f"  this is the Section 4.5.2 bottleneck number. Retrieval latency should be unchanged "
              f"between the arms -- the read path is identical; any difference there is host noise "
              f"or a different cluster count, not a design effect.")
    if exhaustive.get("device") != hierarchical.get("device"):
        print(f"\n  WARNING: the two runs are on different devices "
              f"({exhaustive.get('device')} vs {hierarchical.get('device')}) -- timings are not comparable.")
print("\ndone.")
