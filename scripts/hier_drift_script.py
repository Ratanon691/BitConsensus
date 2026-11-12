"""
Bonus variant, DRIFT RESILIENCE (the Section 4.3 experiment, Figures 4.1-4.2 and Table 4.4) on the
HIERARCHICAL ingestion path.

Runs scripts/drift_curve_script.py -- the script that produced the drift curves -- verbatim, with
ingestion_mode = 1 set before the Manager is built. The stream (android -> english -> gaming, in
full, warm-up on 40% of android), the 5,000-document checkpoint cadence, the fair per-domain and
whole-corpus scoring, the SOFT K=3 / 5,000-budget read and the self-miss probe are all the original
script's.

THE FAISS BASELINES ARE SHARED, NOT RE-RUN PER ARM. Flat, HNSW and IVF never touch BitConsensus's
ingestion path, so their curves are identical by construction; re-running them per arm would only
burn GPU hours and add run-to-run noise to the baselines. The plot stage reuses whichever
curve_faiss_s<seed>.json already exists -- the Chapter 4 run's, or one produced by --stage=faiss.

RUN THE CONTROL ARM FIRST. --mode=exhaustive runs the same stage through the same wrapper with
nothing patched; every checkpoint must match the Chapter 4 run exactly at the same seed and device.

Stages, mirroring the Chapter 4 script:
  python -m scripts.hier_drift_script --mode=exhaustive --seed=0       # the control stream
  python -m scripts.hier_drift_script --t=2 --seed=0                   # stream and measure
  python -m scripts.hier_drift_script --stage=faiss --seed=0           # only if the baselines are missing
  python -m scripts.hier_drift_script --t=2 --seed=0 --stage=plot      # figures + regenerable data
  # local smoke (tiny, no GPU):
  python -m scripts.hier_drift_script --t=2 --stage=bitconsensus --pseudo --sample=400

Everything lands in bench_tmp/hier_t<t>/; the exhaustive results at the canonical paths are put
back untouched. Render the figures from the variant's data file with
  python -m scripts.plot_drift_curve bench_tmp/hier_t<t>/drift_curve_data_s<seed>.json
"""
import os
import sys

from scripts.hier_variant_common import (CONTROL_DIRECTORY, archived_name, baseline_for, confirm_mode,
                                         destination_directory, first_existing, get_arg,
                                         missing_baseline_note, read_json, run_chapter4_script,
                                         select_ingestion_mode, selected_mode)

mode = selected_mode()
entry_points = int(get_arg("--t", "2"))
seed = int(get_arg("--seed", "0"))
stage = get_arg("--stage", "bitconsensus")
pseudo = "--pseudo" in sys.argv
sample = get_arg("--sample", None)
if stage not in ("bitconsensus", "faiss", "plot"):
    raise SystemExit("--stage must be bitconsensus, faiss or plot")

suffix = f"_s{seed}" + ("_pseudo" if pseudo else "")
curve_bitconsensus = f"bench_tmp/curve_bc{suffix}.json"
curve_manifest = f"bench_tmp/curve_manifest{suffix}.json"
curve_faiss = f"bench_tmp/curve_faiss{suffix}.json"
curve_data = f"drift_curve_data{suffix}.json"

if stage == "faiss":
    # the baselines never touch BitConsensus's ingestion path, so nothing is patched and the result
    # is shared by both arms
    destination = CONTROL_DIRECTORY
    os.makedirs(destination, exist_ok=True)
    print("[stage=faiss] the FAISS baselines are independent of the ingestion path: nothing is "
          "patched, and the result is shared by both arms.")
else:
    destination = select_ingestion_mode(mode, entry_points)
this_label = "hier" if mode == "hierarchical" else "ctrl"

# the Chapter 4 script takes a positional stage and SPACE-separated flags, so its command line is
# rebuilt here rather than forwarded verbatim
script_argv = [stage, "--seed", str(seed)]
if pseudo:
    script_argv.append("--pseudo")
if sample:
    script_argv.extend(["--sample", sample])

if stage == "faiss":
    # the manifest is built from the corpus, not from the index, so it is identical in both arms;
    # whichever arm has already run supplies it
    manifest_source = first_existing(curve_manifest,
                                     archived_name(curve_manifest),
                                     os.path.join(CONTROL_DIRECTORY, f"curve_manifest{suffix}.json"),
                                     os.path.join(destination_directory(entry_points),
                                                  f"curve_manifest{suffix}.json"))
    if manifest_source is None:
        raise SystemExit(f"no curve_manifest{suffix}.json anywhere: run the bitconsensus stage first "
                         f"(it writes the manifest and the corpus exports the baselines read)")
    run_chapter4_script(
        "scripts.drift_curve_script", script_argv,
        output_patterns=[curve_faiss],
        destination=destination,
        stage_in={} if manifest_source == curve_manifest else {curve_manifest: manifest_source})
    print(f"  manifest taken from {manifest_source} (corpus-derived, identical in both arms)")
elif stage == "bitconsensus":
    namespace = run_chapter4_script(
        "scripts.drift_curve_script", script_argv,
        output_patterns=[curve_bitconsensus, curve_manifest,
                         f"bench_tmp/drift_structure{suffix}_after_*.pt"],
        destination=destination)
    confirm_mode(mode, namespace)
    # note: the dense/packed corpus exports the faiss stage consumes are rewritten in place with
    # identical content (they come from the corpus loader, not the index), so they are left alone.

    hierarchical = read_json(f"{destination}/curve_bc{suffix}.json")
    baseline_path, baseline_label = baseline_for(mode, f"curve_bc{suffix}.json", curve_bitconsensus)
    exhaustive = read_json(baseline_path)
    manifest = read_json(f"{destination}/curve_manifest{suffix}.json")
    domains = (manifest or {}).get("domains") or []
    if hierarchical is None:
        raise SystemExit("the run produced no checkpoint file to compare")
    if exhaustive is None:
        missing_baseline_note(baseline_path)
    else:
        by_present = {row["present"]: row for row in exhaustive}
        print(f"\n================ DRIFT (Section 4.3) | seed {seed} | {baseline_label} vs "
              + (f"hierarchical t={entry_points}" if mode == "hierarchical" else "exhaustive control")
              + " ================")
        print(f"  whole = whole-corpus fair nDCG@10; d = this run - {baseline_label} at the same checkpoint")
        header = (f"  {'docs':>7} | {'whole (base)':>12} | {'whole (' + this_label + ')':>13} | {'d whole':>8} | "
                  f"{'d self-miss':>11} | {'base clusters':>15} | {'super-less':>10}")
        print(header)
        print("  " + "-" * (len(header) - 2))
        for row in hierarchical:
            reference = by_present.get(row["present"])
            if reference is None:
                continue

            def delta(key):
                if row.get(key) is None or reference.get(key) is None:
                    return "-"
                return f"{row[key] - reference[key]:+.3f}"

            whole_exhaustive = "-" if reference.get("whole") is None else f"{reference['whole']:.3f}"
            whole_hierarchical = "-" if row.get("whole") is None else f"{row['whole']:.3f}"
            print(f"  {row['present']:>7} | {whole_exhaustive:>12} | {whole_hierarchical:>13} | "
                  f"{delta('whole'):>8} | {delta('self_miss'):>11} | "
                  f"{str(reference['base_clusters']) + '/' + str(row['base_clusters']):>15} | "
                  f"{str(reference['super_less']) + '/' + str(row['super_less']):>10}")

        for domain_index, name in enumerate(domains):
            pairs = [(row["per_dom"][domain_index], by_present[row["present"]]["per_dom"][domain_index])
                     for row in hierarchical
                     if row["present"] in by_present
                     and domain_index < len(row["per_dom"])
                     and domain_index < len(by_present[row["present"]]["per_dom"])
                     and row["per_dom"][domain_index] is not None
                     and by_present[row["present"]]["per_dom"][domain_index] is not None]
            if not pairs:
                continue
            onset = pairs[0]
            final = pairs[-1]
            mean_delta = sum(h - e for h, e in pairs) / len(pairs)
            print(f"\n  domain {name}: onset checkpoint {onset[1]:.3f} -> {onset[0]:.3f} "
                  f"({onset[0] - onset[1]:+.3f}) | end of stream {final[1]:.3f} -> {final[0]:.3f} "
                  f"({final[0] - final[1]:+.3f}) | mean over {len(pairs)} checkpoints {mean_delta:+.4f}")
        if mode == "exhaustive":
            mismatched = [row["present"] for row in hierarchical
                          if row["present"] in by_present
                          and (row.get("whole"), row.get("self_miss"), row.get("base_clusters"))
                          != (by_present[row["present"]].get("whole"),
                              by_present[row["present"]].get("self_miss"),
                              by_present[row["present"]].get("base_clusters"))]
            if not mismatched:
                print("\n  CONTROL PASSED: every checkpoint matches the Chapter 4 run exactly. The "
                      "wrapper changes nothing; a hierarchical delta measured against it is real.")
            else:
                print(f"\n  CONTROL: {len(mismatched)} checkpoint(s) differ from the Chapter 4 run "
                      f"(first at {mismatched[0]} documents). At the same seed, corpus and device these "
                      f"must match exactly -- find out why before trusting any hierarchical delta.")
        else:
            print("\n  the onset columns are the ones that matter: a pruned ingestion path sees fewer "
                  "candidates exactly when the arriving domain has no cluster that fits it.")
else:
    faiss_source = first_existing(curve_faiss, archived_name(curve_faiss),
                                  os.path.join(CONTROL_DIRECTORY, f"curve_faiss{suffix}.json"))
    if faiss_source is None:
        raise SystemExit(f"no curve_faiss{suffix}.json: the plot stage needs the FAISS baselines. "
                         f"Either the Chapter 4 run already produced them, or run "
                         f"`python -m scripts.hier_drift_script --stage=faiss --seed={seed}` once.")
    staged = {curve_bitconsensus: f"{destination}/curve_bc{suffix}.json",
              curve_manifest: f"{destination}/curve_manifest{suffix}.json"}
    if faiss_source != curve_faiss:
        staged[curve_faiss] = faiss_source
    run_chapter4_script(
        "scripts.drift_curve_script", script_argv,
        output_patterns=[curve_data, f"drift_curve{suffix}.pdf", f"drift_curve{suffix}.png",
                         f"drift_curve{suffix}_perdomain.pdf", f"drift_curve{suffix}_perdomain.png"],
        destination=destination,
        stage_in=staged)
    print(f"\n  the FAISS baselines came from {faiss_source} -- shared by both arms and unchanged, "
          f"because the baselines never touch BitConsensus's ingestion path.")
    print(f"  restyle locally: python -m scripts.plot_drift_curve {destination}/{curve_data}")
print("\ndone.")
