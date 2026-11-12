"""Premise-check for the deletion/churn path (FAISS only — zero engine changes).

Question: as deletions accumulate, does FAISS **HNSW** degrade (it CANNOT truly remove nodes
— remove_ids throws) versus a clean rebuild? And does **IVF** — which CAN remove_ids natively
— stay clean? If HNSW-tombstone falls below HNSW-rebuild as the deleted fraction grows, HNSW
has a real deletion weakness worth targeting; if not, the path is a dead end (found cheaply).

Design: build once on N docs, then at growing deleted-fraction f, all methods must return only
LIVE docs, scored on the queries' LIVE relevant docs, at FIXED retrieval cost (over-fetch 100,
take top-10). Compares:
  HNSW tombstone  — full graph, filter deleted from results (the only thing HNSW can do w/o rebuild)
  HNSW rebuild    — fresh graph on live docs only (clean, but the expensive real-world fix)
  IVF  remove_ids — native deletion (remove from inverted lists), no rebuild
  IVF  rebuild    — fresh IVF on live docs

FAISS+numpy only (no torch) so it never touches the engine. Two-stage (faiss+torch segfault in
one process on macOS):
    python -m scripts.churn_faiss_script export dataset/quora
    python -m scripts.churn_faiss_script run    dataset/quora
"""
import os
import sys
import json

BENCH = "bench_tmp"
DC = f"{BENCH}/churn_dc.npy"
DQ = f"{BENCH}/churn_dq.npy"
FRACTIONS = [0.0, 0.2, 0.4, 0.6, 0.8]
K_FETCH, K = 100, 10          # fixed cost: over-fetch 100, evaluate nDCG@10
HNSW_M, EF_CONSTRUCTION, EF_SEARCH = 32, 200, 64
IVF_NLIST_FRAC, IVF_NPROBE = 0.03, 16

stage = sys.argv[1] if len(sys.argv) > 1 else None
DATA = sys.argv[2] if len(sys.argv) > 2 else "dataset/quora"

if stage == "export":
    import torch
    os.makedirs(BENCH, exist_ok=True)
    for src_name, dst in (("dense_corpus", DC), ("dense_queries", DQ)):
        import numpy as np
        t = torch.load(f"{DATA}/{src_name}.pt", weights_only=True)
        np.save(dst, t.numpy())
        print(f"{src_name}: {tuple(t.shape)} -> {dst}")
    print("export done.")

elif stage == "run":
    import numpy as np
    import faiss
    import pytrec_eval
    from scripts.beir_data import load_beir

    dc = np.ascontiguousarray(np.load(DC).astype("float32")); faiss.normalize_L2(dc)
    dq = np.ascontiguousarray(np.load(DQ).astype("float32")); faiss.normalize_L2(dq)
    _, _, _, _, qrels_raw = load_beir(DATA)
    ids = json.load(open(f"{DATA}/sample_ids.json"))
    cids, qids = ids["corpus_ids"], ids["query_ids"]
    gid_pos = {c: i for i, c in enumerate(cids)}       # gid -> position
    N, dim = dc.shape
    nlist = max(1, min(int(IVF_NLIST_FRAC * N), N // 40))
    print(f"{DATA}: N={N} docs | {len(qids)} queries | over-fetch {K_FETCH}, nDCG@{K}, fixed cost")

    def new_hnsw(vecs):
        ix = faiss.IndexHNSWFlat(dim, HNSW_M); ix.hnsw.efConstruction = EF_CONSTRUCTION
        ix.add(vecs); ix.hnsw.efSearch = EF_SEARCH
        return ix

    def new_ivf(vecs):
        nl = max(1, min(int(IVF_NLIST_FRAC * len(vecs)), len(vecs) // 40))
        base = faiss.IndexIVFFlat(faiss.IndexFlatIP(dim), dim, nl, faiss.METRIC_INNER_PRODUCT)
        base.train(vecs)
        base.nprobe = IVF_NPROBE
        base.add(vecs)                                 # add order = sequential ids 0..len-1
        return base

    # built ONCE on the full corpus (the "add-only / can't-remove" starting point)
    hnsw_full = new_hnsw(dc)
    ivf_full = new_ivf(dc)

    def score(run, ev, qrels):
        per = ev.evaluate(run); nq = max(len(qrels), 1)
        return (sum(x.get("ndcg_cut_10", 0.0) for x in per.values()) / nq,
                sum(x.get("recall_100", 0.0) for x in per.values()) / nq)

    print(f"\n{'deleted%':>8}{'HNSW tomb':>11}{'HNSW rebuild':>14}{'IVF remove':>12}{'IVF rebuild':>13}"
          f"{'  (HNSW tomb−rebuild = the weakness)'}")
    for f in FRACTIONS:
        rng = np.random.default_rng(0)
        deleted = set(rng.choice(N, int(f * N), replace=False).tolist()) if f > 0 else set()
        live_pos = np.array([i for i in range(N) if i not in deleted], dtype=np.int64)
        live_set = set(live_pos.tolist())

        # queries scored on their LIVE relevant docs only (drop queries with none left)
        qrels = {}
        for q in qids:
            rels = {d: s for d, s in qrels_raw.get(q, {}).items()
                    if s > 0 and d in gid_pos and gid_pos[d] in live_set}
            if rels:
                qrels[q] = rels
        ev = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut_10", "recall_100"})

        # --- HNSW tombstone: full graph, over-fetch, drop deleted, take top-K (fixed cost) ---
        _, I = hnsw_full.search(dq, K_FETCH)
        run = {}
        for qi, q in enumerate(qids):
            kept = [p for p in I[qi] if p >= 0 and p not in deleted][:K]
            run[q] = {cids[p]: -r for r, p in enumerate(kept)}
        hnsw_tomb = score(run, ev, qrels)

        # --- HNSW rebuild on live docs only ---
        hnsw_reb = new_hnsw(dc[live_pos])
        _, I = hnsw_reb.search(dq, K)
        run = {q: {cids[live_pos[p]]: -r for r, p in enumerate(row) if p >= 0}
               for q, row in zip(qids, I)}
        hnsw_rebuild = score(run, ev, qrels)

        # --- IVF native remove_ids (no rebuild) ---
        ivf_rm = ivf_full
        if deleted:
            ivf_rm.remove_ids(faiss.IDSelectorBatch(np.array(sorted(deleted), dtype='int64')))
        _, I = ivf_rm.search(dq, K)
        run = {q: {cids[p]: -r for r, p in enumerate(row) if p >= 0} for q, row in zip(qids, I)}
        ivf_remove = score(run, ev, qrels)
        # rebuild ivf_full for the next fraction (remove_ids mutates it)
        ivf_full = new_ivf(dc)

        # --- IVF rebuild on live docs only ---
        ivf_reb = new_ivf(dc[live_pos])
        _, I = ivf_reb.search(dq, K)
        run = {q: {cids[live_pos[p]]: -r for r, p in enumerate(row) if p >= 0}
               for q, row in zip(qids, I)}
        ivf_rebuild = score(run, ev, qrels)

        gap = hnsw_tomb[0] - hnsw_rebuild[0]
        print(f"{int(f*100):>7}%{hnsw_tomb[0]:>11.3f}{hnsw_rebuild[0]:>14.3f}"
              f"{ivf_remove[0]:>12.3f}{ivf_rebuild[0]:>13.3f}   Δ={gap:+.3f}")

    print("\nread: does 'HNSW tomb' fall below 'HNSW rebuild' (Δ grows more negative) as deletion")
    print("grows? If yes -> HNSW has a real deletion weakness (dead nodes waste the fixed budget).")
    print("Compare IVF remove ≈ IVF rebuild -> IVF deletes natively; the weakness is HNSW-specific.")

else:
    print(__doc__)
