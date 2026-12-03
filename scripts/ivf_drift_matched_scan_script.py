"""The drift experiment's frozen-IVF arm, swept over nprobe to find matched scan depth.

drift_curve_script.py reports the frozen IVF quantizer at nprobe=16. Because that index is
trained once on domain 0 (22,998 documents -> nlist=574) and then only added to, its cells
fatten as the stream grows: by 108,520 documents a cell holds ~189, so nprobe=16 reads about
2.8% of the corpus while BitConsensus is held to a 5,000-document budget (~4.6%). The gap is
narrower than the static table's 0.6%-vs-5%, but it is still unequal AND it moves across
checkpoints, so this sweeps nprobe and reads the drift gap at equal scan.

Only the IVF and Flat arms run here. The BitConsensus arm needs no re-run: the drift stream,
the checkpoints and the fair filter are all properties of the data, not of the index, so this
reproduces them from the dataset directly rather than from a stage-1 manifest. Protocol is
copied from drift_curve_script.py and must stay copied:

  - domains concatenated android -> english -> gaming, add-only, no rebuilds
  - IVF quantizer trained ONCE on domain 0, nlist = min(3% of |dom0|, |dom0|/40)
  - checkpoints = {post-warm-up, every 5,000 after it, every domain end, the total}
  - FAIR filter: a query is scored only once every one of its relevant documents has arrived
  - documents ranked by position in the returned list (score = -rank), positions >= present
    dropped, top-100 cap, nDCG@10 per domain and pooled over all answerable queries

The self-check is the gaming-domain gap to Flat at nprobe=16: the reported figure is 0.154.

Two stages, because faiss and torch abort when sharing a process on macOS:

    python -m scripts.ivf_drift_matched_scan_script
    python -m scripts.ivf_drift_matched_scan_script export   # torch
    python -m scripts.ivf_drift_matched_scan_script ivf      # faiss + report
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

BENCH = "bench_tmp"
DENSE_EXPORT = f"{BENCH}/ivf_drift_dense.npy"
QUERY_EXPORT = f"{BENCH}/ivf_drift_queries_{{}}.npy"
MANIFEST_EXPORT = f"{BENCH}/ivf_drift_manifest.json"

DOMAINS = ["dataset/cqadupstack/android",
           "dataset/cqadupstack/english",
           "dataset/cqadupstack/gaming"]
WARMUP_FRACTION = 0.4               # of domain 0, as in drift_curve_script.py
CHECKPOINT_EVERY = 5000
TOP_K = 100
IVF_NLIST_FRACTION = 0.03
CLUSTERING_SEED = 1234
DEFAULT_NPROBE_SWEEP = "1,4,8,16,24,32,48,64,96,128,192"

# BitConsensus on this stream, from the reported drift run: gap to exact search on the
# newest domain. Reference only -- not re-run here.
BITCONSENSUS_NEWEST_DOMAIN_GAP = 0.051
BITCONSENSUS_READ_BUDGET = 5000
REPORTED_IVF_GAP_AT_NPROBE_16 = 0.154


# ---------------------------------------------------------------- stage 1: torch process
def stage_export():
    import torch
    from scripts.beir_data import load_beir

    for directory in DOMAINS:
        for required in ("dense_corpus.pt", "dense_queries.pt", "sample_ids.json"):
            if not os.path.exists(f"{directory}/{required}"):
                raise SystemExit(
                    f"missing {directory}/{required} — run the static script once to encode:\n"
                    f"    python -m scripts.ivf_matched_scan_script")

    corpus_parts, position_to_global_id, bounds, offset = [], [], [], 0
    domain_records = []

    for directory in DOMAINS:
        name = os.path.basename(directory.rstrip("/"))
        ids = json.load(open(f"{directory}/sample_ids.json"))
        corpus_ids, query_ids = ids["corpus_ids"], ids["query_ids"]
        _, _, _, _, raw_qrels = load_beir(directory)

        corpus_parts.append(torch.load(f"{directory}/dense_corpus.pt", weights_only=True).float().cpu())
        dense_queries = torch.load(f"{directory}/dense_queries.pt", weights_only=True).float().cpu()

        # namespace ids exactly as drift_curve_script._namespace does
        query_id_set = set(query_ids)
        corpus_global_ids = [f"{name}:{c}" for c in corpus_ids]
        query_global_ids = [f"{name}:{q}" for q in query_ids]
        qrels = {f"{name}:{q}": {f"{name}:{d}": s for d, s in rels.items()}
                 for q, rels in raw_qrels.items() if q in query_id_set}

        bounds.append((offset, offset + len(corpus_global_ids)))
        position_to_global_id.extend(corpus_global_ids)
        offset += len(corpus_global_ids)

        domain_records.append({"name": name, "query_global_ids": query_global_ids, "qrels": qrels})
        np.save(QUERY_EXPORT.format(name), dense_queries.numpy().astype("float32"))

    global_id_to_position = {g: i for i, g in enumerate(position_to_global_id)}

    # answerable-from: the latest stream position among a query's relevant documents
    for record in domain_records:
        answer_from = {}
        for query_global_id, relevant in record["qrels"].items():
            positions = [global_id_to_position[d] for d in relevant if d in global_id_to_position]
            answer_from[query_global_id] = max(positions) if positions else -1
        record["answer_from"] = answer_from

    corpus = torch.cat(corpus_parts).numpy().astype("float32")
    total = corpus.shape[0]
    warm_count = int(WARMUP_FRACTION * (bounds[0][1] - bounds[0][0]))
    checkpoints = {warm_count, total}
    checkpoints.update(p for p in range(CHECKPOINT_EVERY, total + 1, CHECKPOINT_EVERY) if p > warm_count)
    checkpoints.update(hi for _, hi in bounds if hi > warm_count)

    os.makedirs(BENCH, exist_ok=True)
    np.save(DENSE_EXPORT, corpus)
    json.dump({"bounds": bounds, "total": total, "warm_count": warm_count,
               "checkpoints": sorted(checkpoints),
               "position_to_global_id": position_to_global_id,
               "domains": domain_records},
              open(MANIFEST_EXPORT, "w"))
    print(f"stage 1 done: stream {corpus.shape} | bounds {bounds} | "
          f"{len(checkpoints)} checkpoints -> {BENCH}/", flush=True)


# ---------------------------------------------------------------- stage 2: faiss process
def score_index(index, present, manifest, query_vectors, pytrec_eval):
    """Per-domain and pooled nDCG@10 under the fair filter. Mirrors drift_curve_script.score."""
    bounds = manifest["bounds"]
    position_to_global_id = manifest["position_to_global_id"]
    per_domain, pooled_run, pooled_qrels = [], {}, {}
    queries_searched = 0

    for domain_index, (low, _) in enumerate(bounds):
        if low >= present:
            per_domain.append(None)
            continue
        record = manifest["domains"][domain_index]
        query_global_ids = record["query_global_ids"]
        qrels = record["qrels"]
        answer_from = record["answer_from"]
        keep = [i for i, global_id in enumerate(query_global_ids)
                if 0 <= answer_from.get(global_id, -1) < present]
        if not keep:
            per_domain.append(None)
            continue

        _, positions = index.search(query_vectors[record["name"]][keep], TOP_K)
        queries_searched += len(keep)
        run = {}
        for row, query_index in zip(positions.tolist(), keep):
            global_id = query_global_ids[query_index]
            run[global_id] = {position_to_global_id[document]: -float(rank)
                              for rank, document in enumerate(row) if 0 <= document < present}
            pooled_run[global_id] = run[global_id]
            pooled_qrels[global_id] = qrels[global_id]

        evaluator = pytrec_eval.RelevanceEvaluator({g: qrels[g] for g in run}, {"ndcg_cut_10"})
        evaluated = evaluator.evaluate(run)
        per_domain.append(sum(x.get("ndcg_cut_10", 0.0) for x in evaluated.values()) / len(run))

    whole = None
    if pooled_run:
        evaluator = pytrec_eval.RelevanceEvaluator(pooled_qrels, {"ndcg_cut_10"})
        evaluated = evaluator.evaluate(pooled_run)
        whole = sum(x.get("ndcg_cut_10", 0.0) for x in evaluated.values()) / len(pooled_run)
    return per_domain, whole, queries_searched


def stage_ivf(nprobe_specification, out_path):
    import faiss
    import pytrec_eval

    if not os.path.exists(MANIFEST_EXPORT):
        raise SystemExit(f"{MANIFEST_EXPORT} missing — run the export stage first")

    manifest = json.load(open(MANIFEST_EXPORT))
    bounds = manifest["bounds"]
    checkpoints = manifest["checkpoints"]
    total = manifest["total"]

    corpus = np.ascontiguousarray(np.load(DENSE_EXPORT))
    faiss.normalize_L2(corpus)
    dimension = corpus.shape[1]

    query_vectors = {}
    for record in manifest["domains"]:
        vectors = np.ascontiguousarray(np.load(QUERY_EXPORT.format(record["name"])))
        faiss.normalize_L2(vectors)
        query_vectors[record["name"]] = vectors

    domain_zero = corpus[bounds[0][0]:bounds[0][1]]
    nlist = max(1, min(int(IVF_NLIST_FRACTION * len(domain_zero)), len(domain_zero) // 40))
    nprobe_values = [int(v) for v in nprobe_specification.split(",")]
    domain_names = [record["name"] for record in manifest["domains"]]

    print(f"stream {total:,} documents | bounds {bounds}", flush=True)
    print(f"frozen quantizer trained on {domain_names[0]} only: {len(domain_zero):,} documents "
          f"-> nlist {nlist} (final density {total / nlist:.0f} docs/cell)", flush=True)

    # Flat is the exact reference the drift gap is measured against
    flat_index = faiss.IndexFlatIP(dimension)
    # ONE IVF index: nprobe is a search-time knob, so every nprobe reads the same stored
    # vectors and the same frozen quantizer. Building one index per nprobe would hold
    # eleven copies of the corpus (~1.8 GB) for no change in result.
    quantizer = faiss.IndexFlatIP(dimension)
    ivf_index = faiss.IndexIVFFlat(quantizer, dimension, nlist, faiss.METRIC_INNER_PRODUCT)
    ivf_index.cp.seed = CLUSTERING_SEED
    ivf_index.train(domain_zero)
    print(f"trained the frozen quantizer; sweeping nprobe "
          f"{min(nprobe_values)}-{max(nprobe_values)} at search time", flush=True)

    added = 0
    rows = []
    for present in checkpoints:
        flat_index.add(corpus[added:present])
        ivf_index.add(corpus[added:present])
        added = present

        flat_per_domain, flat_whole, _ = score_index(flat_index, present, manifest,
                                                      query_vectors, pytrec_eval)
        row = {"present": present, "flat": {"per_domain": flat_per_domain, "whole": flat_whole},
               "ivf": {}}
        for nprobe in nprobe_values:
            ivf_index.nprobe = min(nprobe, nlist)
            faiss.cvar.indexIVF_stats.reset()
            per_domain, whole, queries_searched = score_index(ivf_index, present, manifest,
                                                               query_vectors, pytrec_eval)
            scanned = faiss.cvar.indexIVF_stats.ndis / max(queries_searched, 1)
            row["ivf"][str(nprobe)] = {"per_domain": per_domain, "whole": whole,
                                       "scanned_per_query": scanned,
                                       "scan_percent": 100.0 * scanned / present}
        rows.append(row)
        matched = row["ivf"][str(nprobe_values[len(nprobe_values) // 2])]
        print(f"[{present:>7,}] flat whole={flat_whole:.3f} | "
              f"ivf(np={nprobe_values[len(nprobe_values)//2]}) whole={matched['whole']:.3f} "
              f"scan={matched['scan_percent']:.2f}%", flush=True)

    final = rows[-1]
    newest = len(bounds) - 1
    flat_newest = final["flat"]["per_domain"][newest]
    bitconsensus_scan_percent = 100.0 * BITCONSENSUS_READ_BUDGET / total

    print(f"\n{'=' * 104}")
    print(f"Frozen-IVF drift arm at {total:,} documents (end of stream), newest domain = "
          f"{domain_names[newest]}")
    print(f"Flat (exact) on {domain_names[newest]}: {flat_newest:.3f} — the drift gap is measured "
          f"against this")
    print(f"{'=' * 104}")
    header = (f"{'nprobe':>7} {'scanned/q':>11} {'scan%':>7} "
              + " ".join(f"{name:>9}" for name in domain_names)
              + f" {'whole':>7} {'gap':>7}")
    print(header)
    print("-" * len(header))

    gaps = {}
    for nprobe in nprobe_values:
        entry = final["ivf"][str(nprobe)]
        gap = flat_newest - entry["per_domain"][newest]
        gaps[nprobe] = gap
        per_domain_text = " ".join(
            f"{value:>9.3f}" if value is not None else f"{'—':>9}" for value in entry["per_domain"])
        print(f"{nprobe:>7} {entry['scanned_per_query']:>11,.0f} {entry['scan_percent']:>6.2f}% "
              f"{per_domain_text} {entry['whole']:>7.3f} {gap:>7.3f}")
    print("-" * len(header))

    matched_nprobe = min(nprobe_values,
                         key=lambda n: abs(final["ivf"][str(n)]["scan_percent"]
                                           - bitconsensus_scan_percent))
    print(f"\nBitConsensus on this stream: budget {BITCONSENSUS_READ_BUDGET:,} documents "
          f"(~{bitconsensus_scan_percent:.2f}% at the final checkpoint)")
    print(f"  reported gap to exact search on {domain_names[newest]}: "
          f"{BITCONSENSUS_NEWEST_DOMAIN_GAP:.3f}")
    print(f"\nHead-to-head at matched scan:")
    print(f"  IVF nprobe={matched_nprobe} at {final['ivf'][str(matched_nprobe)]['scan_percent']:.2f}% "
          f"scan -> gap {gaps[matched_nprobe]:.3f}")
    print(f"  BitConsensus at ~{bitconsensus_scan_percent:.2f}% scan -> gap "
          f"{BITCONSENSUS_NEWEST_DOMAIN_GAP:.3f}")
    advantage = gaps[matched_nprobe] - BITCONSENSUS_NEWEST_DOMAIN_GAP
    print(f"  BitConsensus is {'ahead' if advantage > 0 else 'behind'} by "
          f"{abs(advantage):.3f} nDCG@10 of drift gap")

    if 16 in gaps:
        print(f"\nSelf-check — nprobe=16 should reproduce the reported frozen-IVF gap "
              f"({REPORTED_IVF_GAP_AT_NPROBE_16:.3f}):")
        print(f"  got {gaps[16]:.3f} at {final['ivf']['16']['scan_percent']:.2f}% scan")

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    json.dump({"config": {"domains": domain_names, "total": total, "bounds": bounds,
                          "warm_count": manifest["warm_count"], "nlist": nlist,
                          "quantizer_training": f"{domain_names[0]} only (frozen)",
                          "clustering_seed": CLUSTERING_SEED, "top_k": TOP_K,
                          "checkpoint_every": CHECKPOINT_EVERY},
               "bitconsensus_reference": {"newest_domain_gap": BITCONSENSUS_NEWEST_DOMAIN_GAP,
                                          "read_budget": BITCONSENSUS_READ_BUDGET,
                                          "scan_percent": bitconsensus_scan_percent,
                                          "source": "reported drift run, not re-run here"},
               "matched_nprobe": matched_nprobe,
               "final_gaps": {str(k): v for k, v in gaps.items()},
               "checkpoints": rows},
              open(out_path, "w"), indent=2)
    print(f"\nwrote {out_path}")


def main():
    parser = argparse.ArgumentParser(description="frozen-IVF drift arm at matched scan depth")
    parser.add_argument("stage", nargs="?", choices=["export", "ivf"], default=None)
    parser.add_argument("--nprobe", default=DEFAULT_NPROBE_SWEEP)
    parser.add_argument("--out", default=f"{BENCH}/ivf_drift_matched_scan.json")
    arguments = parser.parse_args()

    np.random.seed(0)
    if arguments.stage == "export":
        stage_export()
    elif arguments.stage == "ivf":
        stage_ivf(arguments.nprobe, arguments.out)
    else:
        stage_export()
        subprocess.run([sys.executable, "-m", "scripts.ivf_drift_matched_scan_script", "ivf",
                        "--nprobe", arguments.nprobe, "--out", arguments.out], check=True)


if __name__ == "__main__":
    main()
