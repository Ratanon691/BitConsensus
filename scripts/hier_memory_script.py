"""
Bonus variant, MEMORY FOOTPRINT (the Section 4.5.1 measurement, Tables 4.7-4.8) on the HIERARCHICAL
ingestion path.

Runs scripts/memory_footprint_script.py verbatim. The document store dominates the footprint and
does not depend on the ingestion path, so the total should barely move; what can move is the
structural overhead, because it scales with the CLUSTER count and the hierarchical path produces a
different one. That is the number this run is for.

The Chapter 4 script prints its tables but writes no result file, so this wrapper saves the totals
it computed (read straight out of the finished script's namespace, not recomputed) so the two
ingestion paths can be compared numerically. Produce the exhaustive baseline with the same wrapper
and --mode=exhaustive: it runs the identical script with nothing patched.

usage (positional arguments are the Chapter 4 script's own: corpus dirs, then N):
  python -m scripts.hier_memory_script --mode=exhaustive \
     dataset/cqadupstack/android,dataset/cqadupstack/english,dataset/cqadupstack/gaming 100000 --seed=0
  python -m scripts.hier_memory_script --t=2 \
     dataset/cqadupstack/android,dataset/cqadupstack/english,dataset/cqadupstack/gaming 100000 --seed=0
  # add --no-faiss to skip the FAISS baselines (they are identical in both arms)
"""
import json
import os

from scripts.hier_variant_common import (CONTROL_DIRECTORY, confirm_mode, forwarded_flags, get_arg,
                                         missing_baseline_note, print_comparison, read_json,
                                         run_chapter4_script, select_ingestion_mode, selected_mode)

mode = selected_mode()
entry_points = int(get_arg("--t", "2"))
seed = int(get_arg("--seed", "0"))

MEGABYTE = 1_000_000       # the unit Tables 4.7-4.8 are written in; re-read from the script below
result_name = f"memory_s{seed}.json"
control_path = os.path.join(CONTROL_DIRECTORY, result_name)

destination = select_ingestion_mode(mode, entry_points)
result_path = os.path.join(destination, result_name)

namespace = run_chapter4_script(
    "scripts.memory_footprint_script",
    forwarded_flags({"--t", "--mode"}),
    output_patterns=[],                      # the Chapter 4 script writes no result file
    destination=destination)
confirm_mode(mode, namespace)


def taken(name):
    """Read a number the finished script computed. Nothing is recomputed here."""
    return namespace.get(name)


MEGABYTE = taken("MB") or MEGABYTE      # take the unit from the script itself, never assume it


totals = {"mode": mode, "seed": seed, "entry_points": entry_points if mode == "hierarchical" else None,
          "documents": taken("live_document_count"),
          "base_clusters": taken("active_base_clusters"),
          "superclusters": taken("active_superclusters"),
          "super_less": taken("super_less_count"),
          "allocated_mb": (taken("bitconsensus_allocated") or 0) / MEGABYTE,
          "data_only_mb": (taken("bitconsensus_trimmed") or 0) / MEGABYTE,
          "tensors_allocated_mb": (taken("allocated_tensor_bytes") or 0) / MEGABYTE,
          "tensors_data_only_mb": (taken("trimmed_tensor_bytes") or 0) / MEGABYTE,
          "non_tensor_mb": (taken("non_tensor_bytes") or 0) / MEGABYTE,
          "primary_doc_ids": taken("primary_id_count"),
          "secondary_doc_ids": taken("secondary_id_count"),
          "non_tensor_by_structure_mb": {name: size / MEGABYTE for name, size
                                         in (taken("python_structure_bytes") or {}).items()}}
os.makedirs(os.path.dirname(result_path) or ".", exist_ok=True)
json.dump(totals, open(result_path, "w"), indent=1)
print(f"\nsaved totals -> {result_path}")

if mode == "hierarchical":
    exhaustive = read_json(control_path)
    if exhaustive is None:
        missing_baseline_note(control_path)
        print("  (produce it with the same wrapper: --mode=exhaustive, same corpus, same N, same seed. "
              "Section 4.5.1's own run wrote no result file, so the control IS the baseline here.)")
    else:
        def per_document(payload, key):
            documents = payload.get("documents") or 0
            value = payload.get(key)
            return None if not documents or value is None else value * MEGABYTE / documents

        print_comparison(f"MEMORY (Section 4.5.1) | seed {seed} | "
                         f"exhaustive control vs hierarchical t={entry_points}",
                         [("documents", exhaustive.get("documents"), totals.get("documents"), "d"),
                          ("base clusters", exhaustive.get("base_clusters"), totals.get("base_clusters"), "d"),
                          ("superclusters", exhaustive.get("superclusters"), totals.get("superclusters"), "d"),
                          ("allocated MB", exhaustive.get("allocated_mb"), totals.get("allocated_mb"), ".1f"),
                          ("data-only MB", exhaustive.get("data_only_mb"), totals.get("data_only_mb"), ".1f"),
                          ("data-only bytes / document", per_document(exhaustive, "data_only_mb"),
                           per_document(totals, "data_only_mb"), ".0f"),
                          ("tensors, data-only MB", exhaustive.get("tensors_data_only_mb"),
                           totals.get("tensors_data_only_mb"), ".2f"),
                          ("non-tensor state MB", exhaustive.get("non_tensor_mb"),
                           totals.get("non_tensor_mb"), ".2f"),
                          ("secondary doc ids held", exhaustive.get("secondary_doc_ids"),
                           totals.get("secondary_doc_ids"), "d")],
                         baseline_label="exhaustive control", this_label="hierarchical")
        print("  the document store is the same in both arms; read the non-tensor and cluster-count rows.")
else:
    print(f"  this is the control arm: compare its ALLOCATED / TRIMMED totals above against "
          f"Tables 4.7-4.8 by hand ({totals['allocated_mb']:.1f} MB allocated, "
          f"{totals['data_only_mb']:.1f} MB data only, {totals['base_clusters']} base clusters). "
          f"They must match at the same seed, corpus and N.")
print("\ndone.")
