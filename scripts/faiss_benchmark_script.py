"""Three-way retrieval benchmark: BitConsensus vs FAISS HNSW (dense) vs FAISS HNSW (binary).

faiss and torch each bundle their own libomp on macOS and segfault when loaded into one
process, so the benchmark runs as two isolated stages handing data across via bench_tmp/:

    .venv/bin/python -m scripts.faiss_benchmark_script bitconsensus   # torch process
    .venv/bin/python -m scripts.faiss_benchmark_script faiss          # faiss process + report

Sanity check for stage 2: HNSW-binary searches the same Hamming space as the exhaustive
scan in retrieval_eval_script, so its numbers must land near P@10 0.841 / MRR 0.925.
"""
import os
import sys
import json
import random
import time
import numpy as np

BENCH = "bench_tmp"
CACHE_PACKED = "dataset/AG_news/packed_10k.pt"
CACHE_DENSE = "dataset/AG_news/dense_10k.pt"
N_TOTAL, WARMUP_N = 10000, 4000
N_QUERIES, K, RANK_CAP = 500, 10, 100
HNSW_M, EF_CONSTRUCTION, EF_SEARCH = 32, 200, 64

labels = [r["label_text"] for r in json.load(open("dataset/AG_news/AG_news.json"))[:N_TOTAL]]


def score_run(run):
    """run: list of (query_id, ranked_doc_id_list). Relevance = same AG News label.
    Self excluded; ranking capped at RANK_CAP."""
    p_list, rr_list, hits = [], [], 0
    for qid, ranked in run:
        ranked = [d for d in ranked if d != qid][:RANK_CAP]
        rel = [labels[d] == labels[qid] for d in ranked]
        p_list.append(sum(rel[:K]) / K)
        rr_list.append(1.0 / (rel.index(True) + 1) if True in rel else 0.0)
        hits += 1 if any(rel[:K]) else 0
    n = len(run)
    return sum(p_list) / n, sum(rr_list) / n, hits / n


stage = sys.argv[1] if len(sys.argv) > 1 else None

# ---------------- stage 1: torch process ----------------
if stage == "bitconsensus":
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from src.manager import Manager
    from src.utils.warm_up_func import warm_up_pipeline
    from src.utils.maintenance_func import maintenance_cycle
    from src.utils.live_ingestion import live_ingestion
    from src.utils.retriever import batch_retriever

    os.makedirs(BENCH, exist_ok=True)
    random.seed(42)
    query_ids = random.sample(range(N_TOTAL), N_QUERIES)

    packed_cpu = torch.load(CACHE_PACKED, weights_only=True).cpu()
    assert os.path.exists(CACHE_DENSE), "dense cache missing - run once with the encoder available"
    dense = torch.load(CACHE_DENSE, weights_only=True).cpu()

    manager = Manager()
    manager.epoch_threshold = 2000
    packed_hv = packed_cpu.to(manager.device)

    print("BitConsensus: building index (warm-up + stream)...")
    t0 = time.time()
    warm_up_pipeline(manager, packed_hv[:WARMUP_N])
    maintenance_cycle(manager)
    live_ingestion(manager, packed_hv[WARMUP_N:N_TOTAL])
    t_build = time.time() - t0

    t0 = time.time()
    results = batch_retriever(manager, packed_hv[query_ids])
    t_search = time.time() - t0
    bc_run = [[qid, r[0].tolist()] for qid, r in zip(query_ids, results)]

    np.save(f"{BENCH}/packed.npy", packed_cpu.numpy())
    np.save(f"{BENCH}/dense.npy", dense.numpy().astype("float32"))
    json.dump({"query_ids": query_ids, "bc_run": bc_run,
               "t_build": t_build, "t_search": t_search},
              open(f"{BENCH}/stage1.json", "w"))
    print(f"stage 1 done: build {t_build:.1f}s, search {t_search:.1f}s -> {BENCH}/")

# ---------------- stage 2: faiss process (no torch) ----------------
elif stage == "faiss":
    import faiss

    meta = json.load(open(f"{BENCH}/stage1.json"))
    query_ids = meta["query_ids"]
    bc_run = [(qid, ranked) for qid, ranked in meta["bc_run"]]

    packed = np.load(f"{BENCH}/packed.npy")                     # int64 [N, 80]
    dense = np.ascontiguousarray(np.load(f"{BENCH}/dense.npy"))  # float32 [N, 384]
    faiss.normalize_L2(dense)   # L2 on normalized vectors == cosine ranking

    print("FAISS HNSW (dense 384-d)...")
    t0 = time.time()
    hnsw = faiss.IndexHNSWFlat(dense.shape[1], HNSW_M)
    hnsw.hnsw.efConstruction = EF_CONSTRUCTION
    hnsw.add(dense)
    t_dense_build = time.time() - t0
    hnsw.hnsw.efSearch = EF_SEARCH
    t0 = time.time()
    _, idx = hnsw.search(dense[query_ids], RANK_CAP + 1)
    t_dense = time.time() - t0
    dense_run = [(qid, row.tolist()) for qid, row in zip(query_ids, idx)]

    print("FAISS binary HNSW (5120-bit HVs)...")
    packed_bytes = np.ascontiguousarray(packed).view(np.uint8)  # [N, 640]
    t0 = time.time()
    bhnsw = faiss.IndexBinaryHNSW(5120, HNSW_M)
    bhnsw.hnsw.efConstruction = EF_CONSTRUCTION
    bhnsw.add(packed_bytes)
    t_bin_build = time.time() - t0
    bhnsw.hnsw.efSearch = EF_SEARCH
    t0 = time.time()
    _, idx = bhnsw.search(np.ascontiguousarray(packed_bytes[query_ids]), RANK_CAP + 1)
    t_bin = time.time() - t0
    bin_run = [(qid, row.tolist()) for qid, row in zip(query_ids, idx)]

    rows = [
        ("BitConsensus", score_run(bc_run), meta["t_build"], meta["t_search"]),
        ("HNSW dense",   score_run(dense_run), t_dense_build, t_dense),
        ("HNSW binary",  score_run(bin_run), t_bin_build, t_bin),
    ]
    print(f"\n{N_QUERIES} queries | relevance = same label (chance P@{K} = 0.25)")
    print(f"HNSW: M={HNSW_M}, efC={EF_CONSTRUCTION}, efS={EF_SEARCH}\n")
    print(f"{'System':<14} {'P@10':>7} {'MRR':>7} {'Hit@10':>7} {'build':>9} {'search':>10}")
    print("-" * 60)
    for name, (p, mrr, hit), tb, ts in rows:
        print(f"{name:<14} {p:>7.3f} {mrr:>7.3f} {hit:>7.3f} {tb:>8.1f}s {ts / N_QUERIES * 1000:>8.2f}ms")

else:
    print(__doc__)
