"""FAISS IVF at a MATCHED scan budget — the fairness check the static table was missing.

The reported IVF baseline runs at nlist = min(3% of N, N/40) and nprobe = 16, which for a
100,000-document corpus visits 16 of 2,500 cells — about 0.6% of the corpus per query.
BitConsensus is reported at a budget of 5,000 unique documents, and actually scans ~5,138
(5.14%). So the headline comparison gives BitConsensus roughly 8x the scan work. This script
sweeps nprobe so IVF can be read at BitConsensus's own scan depth.

Scan work is MEASURED, not estimated: nprobe/nlist * N assumes equal-sized cells, but IVF
cells are unbalanced and the nearest cells to a query tend to be denser than average. The
counter below is FAISS's own distance-computation count (indexIVF_stats.ndis).

Everything else is held identical to the reported runs on purpose:
  - same corpus order, same judged queries, same prefixed document ids as
    eval_common.load_corpus_and_queries (stage 1 here is its dense twin)
  - same nlist rule as drift_curve_script.py / churn_faiss_script.py
  - same metrics and same top-100 rank cap as eval_common.score_run
  - cosine via L2-normalized vectors + METRIC_INNER_PRODUCT, as in the other FAISS arms

nprobe=16 is kept in the sweep as a self-check: that row should reproduce the reported
IVF numbers (0.474 / 0.725 / 0.477). If it doesn't, the setup has drifted and nothing else
in the table should be trusted.

Two stages, because faiss and torch each bundle their own libomp and abort when loaded into
one process on macOS (same reason faiss_benchmark_script.py and drift_curve_script.py are
staged). Running with no stage argument does both, launching stage 2 as a fresh process:

    python -m scripts.ivf_matched_scan_script
    python -m scripts.ivf_matched_scan_script --n 100000 --nprobe 16,96,128,160

Or drive the stages by hand:

    python -m scripts.ivf_matched_scan_script export     # torch process
    python -m scripts.ivf_matched_scan_script ivf        # faiss process + report
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

BENCH = "bench_tmp"
DENSE_CORPUS_EXPORT = f"{BENCH}/ivf_scan_corpus.npy"
DENSE_QUERIES_EXPORT = f"{BENCH}/ivf_scan_queries.npy"
MANIFEST_EXPORT = f"{BENCH}/ivf_scan_manifest.json"

DEFAULT_DATA = ("cqa:dataset/cqadupstack/android,"
                "dataset/cqadupstack/english,"
                "dataset/cqadupstack/gaming")
DEFAULT_NPROBE_SWEEP = "1,2,4,8,16,24,32,48,64,96,128,160,192,256"

NDCG_METRICS = {"ndcg_cut_10", "recall_100", "recip_rank"}
RANK_CAP = 100                      # eval_common keeps the top 100 per query; recall_100 needs it
IVF_NLIST_FRACTION = 0.03           # same rule as the other FAISS arms
CLUSTERING_SEED = 1234              # k-means init for IVF training, pinned for reproducibility

# BitConsensus at its reported operating point: K=3 entry points, SOFT primary+secondary
# pooling, budget 5,000 unique documents, mean over seeds 0/1/2 on the same 100k corpus and
# qrels. Printed as a reference line only -- this script does not re-run BitConsensus.
#
# These numbers belong to ONE run: CQADupStack android+english+gaming, first 100,000
# documents. They do not transfer to another corpus, so the comparison block is suppressed
# unless the loaded corpus actually is that run (see reference_applies below). The matching
# target is the scan PERCENTAGE, not the absolute count, so a 108,520-document run still
# lines up.
BITCONSENSUS_NDCG = 0.490
BITCONSENSUS_RECALL = 0.768
BITCONSENSUS_MRR = 0.492
BITCONSENSUS_SCANNED_PER_QUERY = 5138.0
BITCONSENSUS_SCAN_PERCENT = 5.138           # 5,138 of 100,000
REFERENCE_CORPUS_SUBSTRING = "cqadupstack"
REFERENCE_DOCUMENT_COUNT = 100000
REFERENCE_COUNT_TOLERANCE = 0.10            # accept 90k-110k as "the reported run"


# ---------------------------------------------------------------- stage 1: torch process
def encode_dense_only(directory, chunk_size=256):
    """Encode one BEIR directory to dense_corpus.pt / dense_queries.pt and nothing else.

    scripts/encode_corpus.py is the general encoder, but it also projects to 5,120
    dimensions and bit-packs -- work this experiment never uses, since IVF runs on the
    384-d vectors. Skipping it roughly halves peak memory, which is what lets this run on
    a laptop that trips encode_corpus.py's 2.5 GB reclaimable-RAM guard. Chunked so only
    `chunk_size` documents are ever in flight, and cached so it happens once per corpus.
    """
    os.environ["HF_HUB_OFFLINE"] = "1"          # the model is cached; never stall on network
    import torch
    from sentence_transformers import SentenceTransformer
    from scripts.beir_data import load_beir
    from src.config import device, model as model_name

    print(f"encoding {directory} (dense only, chunk {chunk_size}) ...", flush=True)
    corpus_ids, corpus_texts, judged_query_ids, query_texts, _ = load_beir(directory)
    encoder = SentenceTransformer(model_name, device=str(device))

    for texts, output_name, label in ((corpus_texts, "dense_corpus", "documents"),
                                      (query_texts, "dense_queries", "queries")):
        chunks = []
        for start in range(0, len(texts), chunk_size):
            chunks.append(encoder.encode(texts[start:start + chunk_size],
                                         convert_to_tensor=True,
                                         show_progress_bar=False).cpu())
            if start % (chunk_size * 40) == 0:
                print(f"  {label}: {min(start + chunk_size, len(texts)):,}/{len(texts):,}", flush=True)
        torch.save(torch.cat(chunks), f"{directory}/{output_name}.pt")
        del chunks
        print(f"  wrote {directory}/{output_name}.pt", flush=True)

    # record the order these tensors were written in, as encode_corpus.py does
    json.dump({"corpus_ids": corpus_ids, "query_ids": judged_query_ids},
              open(f"{directory}/sample_ids.json", "w"))


def stage_export(data_spec, document_limit):
    """Dense twin of eval_common.load_corpus_and_queries: same corpus order, same judged
    queries, same prefixed document ids, exported as .npy so the faiss stage needs no torch.

    Note: qrels is deliberately NOT filtered down to the truncated corpus. eval_common
    behaves the same way -- judged documents beyond --n simply count as unretrieved and
    depress recall equally for every arm. Filtering them here would make these numbers
    incomparable with the reported BitConsensus run.
    """
    import torch
    from scripts.beir_data import load_beir

    if data_spec.startswith("cqa:"):
        directories = data_spec[4:].split(",")
    elif "/" in data_spec or data_spec in ("quora", "scifact"):
        directories = [data_spec if data_spec.startswith("dataset/") else f"dataset/{data_spec}"]
    else:
        raise SystemExit(f"unknown --data={data_spec} (use cqa:dir1,dir2,... or a single dataset dir)")

    for directory in directories:
        if not (os.path.exists(f"{directory}/dense_corpus.pt")
                and os.path.exists(f"{directory}/dense_queries.pt")):
            encode_dense_only(directory)

    corpus_parts, query_parts = [], []
    position_to_document_id, query_ids, qrels = [], [], {}

    for directory in directories:
        name = directory.rstrip("/").split("/")[-1]
        corpus_parts.append(torch.load(f"{directory}/dense_corpus.pt", weights_only=True).float().cpu())
        dense_queries = torch.load(f"{directory}/dense_queries.pt", weights_only=True).float().cpu()

        if os.path.exists(f"{directory}/sample_ids.json"):
            # the sample fixes both corpus and query order, so only the judgements are still needed
            ids = json.load(open(f"{directory}/sample_ids.json"))
            raw_qrels = {}
            with open(f"{directory}/qrels/test.tsv") as qrels_file:
                next(qrels_file)                                  # header
                for line in qrels_file:
                    query_id, document_id, score = line.strip().split("\t")
                    raw_qrels.setdefault(query_id, {})[document_id] = int(score)
        else:
            corpus_ids, _, judged_query_ids, _, raw_qrels = load_beir(directory)
            ids = {"corpus_ids": corpus_ids, "query_ids": judged_query_ids}

        position_to_document_id.extend(f"{name}:{corpus_id}" for corpus_id in ids["corpus_ids"])
        for row, query_id in enumerate(ids["query_ids"]):
            if query_id in raw_qrels:
                global_query_id = f"{name}:{query_id}"
                query_ids.append(global_query_id)
                query_parts.append(dense_queries[row].unsqueeze(0))
                qrels[global_query_id] = {f"{name}:{document}": score
                                          for document, score in raw_qrels[query_id].items()}

    corpus = torch.cat(corpus_parts)[:document_limit].numpy().astype("float32")
    queries = torch.cat(query_parts).numpy().astype("float32")
    position_to_document_id = position_to_document_id[:corpus.shape[0]]

    os.makedirs(BENCH, exist_ok=True)
    np.save(DENSE_CORPUS_EXPORT, corpus)
    np.save(DENSE_QUERIES_EXPORT, queries)
    json.dump({"data": data_spec, "document_limit": document_limit,
               "query_ids": query_ids, "qrels": qrels,
               "position_to_document_id": position_to_document_id},
              open(MANIFEST_EXPORT, "w"))
    print(f"stage 1 done: corpus {corpus.shape} | queries {queries.shape} | "
          f"{len(query_ids):,} judged -> {BENCH}/", flush=True)


# ---------------------------------------------------------------- stage 2: faiss process
def score_run(run, qrels):
    """Identical to eval_common.score_run so the numbers are comparable."""
    import pytrec_eval
    evaluation = pytrec_eval.RelevanceEvaluator(qrels, NDCG_METRICS).evaluate(run)
    count = max(len(evaluation), 1)
    return (sum(result["ndcg_cut_10"] for result in evaluation.values()) / count,
            sum(result["recall_100"] for result in evaluation.values()) / count,
            sum(result["recip_rank"] for result in evaluation.values()) / count)


def search_and_score(index, queries, query_ids, qrels, position_to_document_id,
                     corpus_size, measure_scanned):
    """One full pass over the judged queries. Returns quality, measured scan work, latency."""
    import faiss

    if measure_scanned:
        faiss.cvar.indexIVF_stats.reset()

    start_time = time.time()
    similarity, positions = index.search(queries, RANK_CAP)
    elapsed_seconds = time.time() - start_time

    if measure_scanned:
        # ndis = query-to-document distance computations across the whole pass
        scanned_per_query = faiss.cvar.indexIVF_stats.ndis / max(len(query_ids), 1)
        cells_per_query = faiss.cvar.indexIVF_stats.nlist / max(len(query_ids), 1)
    else:
        scanned_per_query = float(corpus_size)      # exhaustive: every document is compared
        cells_per_query = 0.0

    run = {}
    for row, query_id in enumerate(query_ids):
        # FAISS pads with -1 when a query finds fewer than RANK_CAP results (low nprobe)
        run[query_id] = {position_to_document_id[position]: float(score)
                         for position, score in zip(positions[row], similarity[row])
                         if position >= 0}

    ndcg, recall, mrr = score_run(run, qrels)
    return {"ndcg": ndcg, "recall": recall, "mrr": mrr,
            "scanned_per_query": scanned_per_query,
            "scan_percent": 100.0 * scanned_per_query / max(corpus_size, 1),
            "cells_per_query": cells_per_query,
            "ms_per_query": 1000.0 * elapsed_seconds / max(len(query_ids), 1)}


def stage_ivf(nprobe_specification, out_path):
    import faiss

    if not os.path.exists(MANIFEST_EXPORT):
        raise SystemExit(f"{MANIFEST_EXPORT} missing — run the export stage first")

    manifest = json.load(open(MANIFEST_EXPORT))
    query_ids = manifest["query_ids"]
    qrels = manifest["qrels"]
    position_to_document_id = manifest["position_to_document_id"]

    corpus = np.ascontiguousarray(np.load(DENSE_CORPUS_EXPORT))
    queries = np.ascontiguousarray(np.load(DENSE_QUERIES_EXPORT))
    faiss.normalize_L2(corpus)      # cosine ranking via inner product on unit vectors
    faiss.normalize_L2(queries)

    corpus_size, dimension = corpus.shape
    nlist = max(1, min(int(IVF_NLIST_FRACTION * corpus_size), corpus_size // 40))
    nprobe_values = [int(value) for value in nprobe_specification.split(",")]

    print(f"corpus {corpus_size:,} x {dimension} | {len(query_ids):,} judged queries | "
          f"nlist {nlist:,} (mean {corpus_size / nlist:.1f} docs/cell)", flush=True)

    print("building exhaustive Flat reference ...", flush=True)
    flat_index = faiss.IndexFlatIP(dimension)
    flat_index.add(corpus)
    flat_result = search_and_score(flat_index, queries, query_ids, qrels, position_to_document_id,
                                   corpus_size, measure_scanned=False)
    del flat_index

    print(f"training IVF (nlist={nlist:,}, seed={CLUSTERING_SEED}) ...", flush=True)
    quantizer = faiss.IndexFlatIP(dimension)
    ivf_index = faiss.IndexIVFFlat(quantizer, dimension, nlist, faiss.METRIC_INNER_PRODUCT)
    ivf_index.cp.seed = CLUSTERING_SEED                 # must be set before train()
    ivf_index.train(corpus)
    ivf_index.add(corpus)

    sweep_rows = []
    for nprobe in nprobe_values:
        ivf_index.nprobe = min(nprobe, nlist)
        result = search_and_score(ivf_index, queries, query_ids, qrels, position_to_document_id,
                                  corpus_size, measure_scanned=True)
        result["nprobe"] = ivf_index.nprobe
        result["percent_of_flat_ndcg"] = (100.0 * result["ndcg"] / flat_result["ndcg"]
                                          if flat_result["ndcg"] else 0.0)
        sweep_rows.append(result)
        print(f"  nprobe {ivf_index.nprobe:>4} | scanned {result['scanned_per_query']:>9,.0f} "
              f"({result['scan_percent']:>5.2f}%) | nDCG {result['ndcg']:.3f}", flush=True)

    # match on scan PERCENTAGE so the target survives a different corpus size
    matched_row = min(sweep_rows,
                      key=lambda row: abs(row["scan_percent"] - BITCONSENSUS_SCAN_PERCENT))
    reference_applies = (
        REFERENCE_CORPUS_SUBSTRING in manifest["data"].lower()
        and abs(corpus_size - REFERENCE_DOCUMENT_COUNT) / REFERENCE_DOCUMENT_COUNT
            <= REFERENCE_COUNT_TOLERANCE)

    print(f"\n{'=' * 100}")
    print(f"FAISS IVF quality vs measured scan depth — {corpus_size:,} documents, "
          f"{len(query_ids):,} judged queries")
    print(f"nlist {nlist:,} | cosine (normalized inner product) | rank cap {RANK_CAP} | "
          f"full-corpus quantizer training")
    print(f"{'=' * 100}")
    header = (f"{'nprobe':>7} {'cells/q':>8} {'scanned/q':>11} {'scan%':>7} "
              f"{'nDCG@10':>8} {'R@100':>7} {'MRR@10':>7} {'%Flat':>7} {'ms/q':>7}")
    print(header)
    print("-" * len(header))
    for row in sweep_rows:
        marker = "  <-- matched" if row is matched_row else ""
        print(f"{row['nprobe']:>7} {row['cells_per_query']:>8.1f} {row['scanned_per_query']:>11,.0f} "
              f"{row['scan_percent']:>6.2f}% {row['ndcg']:>8.3f} {row['recall']:>7.3f} "
              f"{row['mrr']:>7.3f} {row['percent_of_flat_ndcg']:>6.1f}% {row['ms_per_query']:>7.2f}"
              f"{marker}")
    print("-" * len(header))
    print(f"{'Flat':>7} {'—':>8} {corpus_size:>11,} {'100.00%':>7} "
          f"{flat_result['ndcg']:>8.3f} {flat_result['recall']:>7.3f} {flat_result['mrr']:>7.3f} "
          f"{'100.0%':>7} {flat_result['ms_per_query']:>7.2f}   (exhaustive ceiling)")

    if not reference_applies:
        print(f"\nNo BitConsensus reference for this corpus — the reported 0.490 / 0.768 / 0.492 "
              f"belongs to\nCQADupStack android+english+gaming at 100,000 documents. "
              f"Read the sweep against Flat only.")
    else:
        print(f"{'BitCon':>7} {'—':>8} {BITCONSENSUS_SCANNED_PER_QUERY:>11,.0f} "
              f"{BITCONSENSUS_SCAN_PERCENT:>6.2f}% {BITCONSENSUS_NDCG:>8.3f} "
              f"{BITCONSENSUS_RECALL:>7.3f} {BITCONSENSUS_MRR:>7.3f} "
              f"{100.0 * BITCONSENSUS_NDCG / flat_result['ndcg'] if flat_result['ndcg'] else 0:>6.1f}% "
              f"{'—':>7}   (reported, seeds 0/1/2 — not re-run here)")

        print(f"\nHead-to-head at matched scan ({matched_row['scan_percent']:.2f}% vs "
              f"{BITCONSENSUS_SCAN_PERCENT:.2f}%):")
        print(f"  IVF   nprobe={matched_row['nprobe']}  nDCG {matched_row['ndcg']:.3f}  "
              f"R@100 {matched_row['recall']:.3f}  MRR {matched_row['mrr']:.3f}")
        print(f"  BitCon               nDCG {BITCONSENSUS_NDCG:.3f}  "
              f"R@100 {BITCONSENSUS_RECALL:.3f}  MRR {BITCONSENSUS_MRR:.3f}")
        print(f"  delta (BitCon - IVF) nDCG {BITCONSENSUS_NDCG - matched_row['ndcg']:+.3f}  "
              f"R@100 {BITCONSENSUS_RECALL - matched_row['recall']:+.3f}  "
              f"MRR {BITCONSENSUS_MRR - matched_row['mrr']:+.3f}")

        sixteen = next((row for row in sweep_rows if row["nprobe"] == 16), None)
        if sixteen is not None:
            print(f"\nSelf-check — nprobe=16 should reproduce the reported IVF row "
                  f"(0.474 / 0.725 / 0.477):")
            print(f"  got {sixteen['ndcg']:.3f} / {sixteen['recall']:.3f} / {sixteen['mrr']:.3f}  "
                  f"at {sixteen['scan_percent']:.2f}% scan")

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    payload = {
        "config": {"data": manifest["data"], "documents": corpus_size, "dimension": dimension,
                   "judged_queries": len(query_ids), "nlist": nlist,
                   "nlist_fraction": IVF_NLIST_FRACTION, "clustering_seed": CLUSTERING_SEED,
                   "rank_cap": RANK_CAP, "metric": "cosine (normalized inner product)",
                   "quantizer_training": "full corpus"},
        "flat": flat_result,
        "bitconsensus_reference": {"applies": reference_applies,
                                   "ndcg": BITCONSENSUS_NDCG, "recall": BITCONSENSUS_RECALL,
                                   "mrr": BITCONSENSUS_MRR,
                                   "scanned_per_query": BITCONSENSUS_SCANNED_PER_QUERY,
                                   "scan_percent": BITCONSENSUS_SCAN_PERCENT,
                                   "source": "static eval, CQADupStack 100k, seeds 0/1/2, "
                                             "not re-run here"},
        "sweep": sweep_rows,
        "matched_nprobe": matched_row["nprobe"],
    }
    json.dump(payload, open(out_path, "w"), indent=2)
    print(f"\nwrote {out_path}")


def main():
    parser = argparse.ArgumentParser(description="FAISS IVF quality as a function of measured scan depth")
    parser.add_argument("stage", nargs="?", choices=["export", "ivf"], default=None,
                        help="omit to run both (stage 2 in a fresh process)")
    parser.add_argument("--data", default=DEFAULT_DATA, help="same --data spec as the other scripts")
    parser.add_argument("--n", type=int, default=100000, help="documents to index")
    parser.add_argument("--nprobe", default=DEFAULT_NPROBE_SWEEP, help="comma-separated nprobe values")
    parser.add_argument("--out", default=f"{BENCH}/ivf_matched_scan.json")
    arguments = parser.parse_args()

    np.random.seed(0)

    if arguments.stage == "export":
        stage_export(arguments.data, arguments.n)
    elif arguments.stage == "ivf":
        stage_ivf(arguments.nprobe, arguments.out)
    else:
        print(f"loading {arguments.data} (limit {arguments.n:,}) ...", flush=True)
        stage_export(arguments.data, arguments.n)
        # fresh process: faiss and torch cannot share one on macOS
        subprocess.run([sys.executable, "-m", "scripts.ivf_matched_scan_script", "ivf",
                        "--nprobe", arguments.nprobe, "--out", arguments.out], check=True)


if __name__ == "__main__":
    main()
