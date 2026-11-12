"""
drift_curve_script.py — FINE-GRAINED drift curve (every 5,000 docs).

Streams three CQADupStack domains (android -> english -> gaming) into BitConsensus
and add-only FAISS baselines (HNSW-float, HNSW-binary, IVF), checkpointing every
CHECKPOINT_EVERY documents. At each checkpoint it scores:
  * per-domain nDCG@10 (each domain on its own queries), and
  * a whole-corpus FAIR aggregate — a query is scored ONLY once ALL of its relevant
    documents have streamed in (removes the "quality climbs because relevant docs
    hadn't arrived yet" confound).

Ingestion is PRODUCTION live_ingestion (flat epoch_threshold interval from src/config.py,
maintenance_cycle + secondary_reassignment every epoch, never a growing AIMD interval).
Each checkpoint measures the NATURAL state left by that streaming -- no forced/extra
maintenance cycle before reading, so what's measured is exactly what production would see.
Retrieval is the proposed design at the operating point: K_OPEN=3 entry points
(superclusters UNION super-less base clusters), SOFT (primary+secondary) pooling, budget
READ_BUDGET_DOCS=5000 unique docs.

Saves the BitConsensus index at the end of every domain (bench_tmp/drift_structure_s<seed>_after_<domain>.pt,
reload with tools.manager_checkpoint.load_manager; doc slot -> corpus id is `pos_to_gid` in the manifest).

Two stages (faiss + torch cannot share one process), then a plot stage:
  python -m scripts.drift_curve_script bitconsensus [--seed S] [--sample N] [--pseudo]
  python -m scripts.drift_curve_script faiss        [--seed S]
  python -m scripts.drift_curve_script plot         [--seed S]

SMOKE TEST FIRST (tiny, ~1 min, no GPU needed):
  python -m scripts.drift_curve_script bitconsensus --pseudo --sample 400
  python -m scripts.drift_curve_script faiss --pseudo --sample 400
  python -m scripts.drift_curve_script plot --pseudo --sample 400
Then the real run on JupyterHub GPU (drop --pseudo/--sample).
"""
import sys, os, json, random

STAGE = sys.argv[1] if len(sys.argv) > 1 else ""
FLAGS = sys.argv[2:]

# ---- protocol knobs -----------------------------------------------------------------------
DOMAINS = ["dataset/cqadupstack/android",
           "dataset/cqadupstack/english",
           "dataset/cqadupstack/gaming"]
WARMUP_FRAC = 0.4              # fraction of domain 0 used to warm up before streaming begins
CHECKPOINT_EVERY = 5000       # measure every this-many documents
READ_BUDGET_DOCS = 5000       # BitConsensus fixed scan budget (unique docs pooled per query)
K_OPEN = 3                    # supercluster entry points opened per query (the operating point)
USE_SECONDARIES = True        # SOFT routing = the PROPOSED design (never flip to False outside an ablation)
TOP_K = 100
METRICS = ("ndcg_cut_10", "recall_100", "recip_rank")
SELF_MISS_PROBE = 500
POST_MAINTENANCE_PROBE = True  # also measure immediately after every natural maintenance cycle
                               # (the regular checkpoints sit 801 insertions after a pass; this
                               #  probe reads the state at 0 insertions after one). Disable with
                               #  --no-post-maint to reproduce the original single-series run.
HNSW_M = 32
EF_CONSTRUCTION = 200
EF_SEARCH = 64
IVF_NLIST_FRAC = 0.03
IVF_NPROBE = 16
BENCH = "bench_tmp"

PSEUDO = "--pseudo" in FLAGS
SAMPLE = int(FLAGS[FLAGS.index("--sample") + 1]) if "--sample" in FLAGS else 0
SEED = int(FLAGS[FLAGS.index("--seed") + 1]) if "--seed" in FLAGS else 0
# the maintenance ablation: ingest the same stream with the cycle switched off, so the two
# arms differ in nothing but whether the structure is ever repaired
NO_MAINTENANCE = "--no-maintenance" in FLAGS
_sfx = f"_s{SEED}" + ("_pseudo" if PSEUDO else "") + ("_nomaint" if NO_MAINTENANCE else "")
OUT_BC = f"{BENCH}/curve_bc{_sfx}.json"
POST_MAINT_ON = (POST_MAINTENANCE_PROBE and "--no-post-maint" not in FLAGS
                 and not NO_MAINTENANCE)
OUT_BC_POST = f"{BENCH}/curve_bc_postmaint{_sfx}.json"
OUT_FAISS = f"{BENCH}/curve_faiss{_sfx}.json"
MANIFEST = f"{BENCH}/curve_manifest{_sfx}.json"
DENSE_EXPORT = f"{BENCH}/curve_dense{_sfx}.npy"
PACKED_EXPORT = f"{BENCH}/curve_packed{_sfx}.npy"       # for binary HNSW
QDENSE_EXPORT = f"{BENCH}/curve_qdense{_sfx}_{{}}.npy"
QPACKED_EXPORT = f"{BENCH}/curve_qpacked{_sfx}_{{}}.npy"
FIG_PDF = f"drift_curve{_sfx}.pdf"
FIG_PNG = f"drift_curve{_sfx}.png"
CURVE_JSON = f"drift_curve_data{_sfx}.json"            # combined, for regenerating the figure
STRUCTURE_EXPORT = f"{BENCH}/drift_structure{_sfx}_after_{{}}.pt"   # BitConsensus index at each domain end


# =========================================================================================
# domain loading (mirrors drift_showdown_script)
# =========================================================================================
def _namespace(name, cids, qids, qrels_raw):
    qset = set(qids)
    cgid = [f"{name}:{c}" for c in cids]
    qgid = [f"{name}:{q}" for q in qids]
    qrels = {f"{name}:{q}": {f"{name}:{d}": s for d, s in rels.items()}
             for q, rels in qrels_raw.items() if q in qset}
    return cgid, qgid, qrels


def load_real_domains(dirs, sample=0):
    import torch
    from scripts.beir_data import load_beir
    doms = []
    for d in dirs:
        name = os.path.basename(d.rstrip("/"))
        ids = json.load(open(f"{d}/sample_ids.json"))
        cids, qids = ids["corpus_ids"], ids["query_ids"]
        pc = torch.load(f"{d}/packed_corpus.pt", weights_only=True)
        pq = torch.load(f"{d}/packed_queries.pt", weights_only=True)
        dc = torch.load(f"{d}/dense_corpus.pt", weights_only=True)
        dq = torch.load(f"{d}/dense_queries.pt", weights_only=True)
        _, _, _, _, qrels_raw = load_beir(d)
        if sample and sample < pc.shape[0]:
            keep = sorted(random.Random(42).sample(range(pc.shape[0]), sample))
            keep_ids = {cids[i] for i in keep}
            qkeep = [i for i, q in enumerate(qids) if any(dd in keep_ids for dd in qrels_raw.get(q, {}))]
            pc, dc = pc[keep], dc[keep]
            cids = [cids[i] for i in keep]
            pq, dq = pq[qkeep], dq[qkeep]
            qids = [qids[i] for i in qkeep]
        cgid, qgid, qrels = _namespace(name, cids, qids, qrels_raw)
        doms.append(dict(name=name, pc=pc, pq=pq, dc=dc, dq=dq,
                         cgid=cgid, qgid=qgid, qrels=qrels))
    return doms


def load_pseudo_domains(k=3, sample=400):
    """Smoke-test only: slice the Quora sample into k fake 'domains'."""
    import torch
    from scripts.beir_data import load_beir
    DATA = "dataset/quora"
    ids = json.load(open(f"{DATA}/sample_ids.json"))
    cids, qids = ids["corpus_ids"], ids["query_ids"]
    pc = torch.load(f"{DATA}/packed_corpus.pt", weights_only=True)
    pq = torch.load(f"{DATA}/packed_queries.pt", weights_only=True)
    dc = torch.load(f"{DATA}/dense_corpus.pt", weights_only=True)
    dq = torch.load(f"{DATA}/dense_queries.pt", weights_only=True)
    _, _, _, _, qrels_raw = load_beir(DATA)
    n = min(sample * k, pc.shape[0])
    doms = []
    per = n // k
    for i in range(k):
        lo, hi = i * per, (i + 1) * per
        sub_cids = cids[lo:hi]
        keep_ids = set(sub_cids)
        sub_qidx = [j for j, q in enumerate(qids) if any(dd in keep_ids for dd in qrels_raw.get(q, {}))]
        cgid, qgid, qrels = _namespace(f"d{i}", sub_cids, [qids[j] for j in sub_qidx], qrels_raw)
        doms.append(dict(name=f"d{i}", pc=pc[lo:hi], pq=pq[sub_qidx], dc=dc[lo:hi], dq=dq[sub_qidx],
                         cgid=cgid, qgid=qgid, qrels=qrels))
    return doms


def build_stream(doms):
    """Concatenate domains in order; return stream tensors, per-doc gid, bounds, and
    query 'answerable-from' positions (a query is answerable once all its relevant docs
    have stream-position < present)."""
    import torch
    pc = torch.cat([d["pc"] for d in doms], dim=0)
    dc = torch.cat([d["dc"] for d in doms], dim=0)
    pos_to_gid, gid_to_pos, bounds, off = [], {}, [], 0
    for d in doms:
        bounds.append((off, off + len(d["cgid"])))
        for c in d["cgid"]:
            gid_to_pos[c] = len(pos_to_gid); pos_to_gid.append(c)
        off += len(d["cgid"])
    # answerable-from: for each domain, per-query the max stream-position among its relevant docs
    for d in doms:
        ans = {}
        for q, rels in d["qrels"].items():
            positions = [gid_to_pos[dd] for dd in rels if dd in gid_to_pos]
            ans[q] = (max(positions) if positions else -1)   # -1 => never answerable (no rel doc in stream)
        d["answer_from"] = ans
    return pc, dc, pos_to_gid, gid_to_pos, bounds


def checkpoint_positions(total, warm_count, bounds):
    """Document counts at which BOTH stages measure: the post-warm-up state, every CHECKPOINT_EVERY docs
    after it, the end of every domain, and the final count. Nothing below warm_count: the BitConsensus
    index already holds warm_count docs, so an earlier checkpoint would compare it against FAISS
    indexes holding fewer docs."""
    points = {warm_count, total}
    points.update(p for p in range(CHECKPOINT_EVERY, total + 1, CHECKPOINT_EVERY) if p > warm_count)
    points.update(hi for _, hi in bounds if hi > warm_count)
    return sorted(points)


# =========================================================================================
# STAGE 1 — BitConsensus streaming, settle + measure every CHECKPOINT_EVERY docs
# =========================================================================================
def stage_bitconsensus():
    import torch, numpy as np, pytrec_eval
    from src.manager import Manager
    from src.utils.warm_up_func import warm_up_pipeline
    from src.utils.live_ingestion import live_ingestion
    from src.utils.maintenance_func import maintenance_cycle
    from src.utils.bitops import hamming_weight, single_unpacking_bits, batch_unpacking_bits
    from src.config import D

    doms = load_pseudo_domains(sample=SAMPLE or 400) if PSEUDO else load_real_domains(DOMAINS, SAMPLE)
    pc, dc, pos_to_gid, gid_to_pos, bounds = build_stream(doms)
    total = pc.shape[0]
    warm_n = int(WARMUP_FRAC * (bounds[0][1] - bounds[0][0]))
    ckpts = checkpoint_positions(total, warm_n, bounds)
    domain_end_names = {hi: d["name"] for d, (_, hi) in zip(doms, bounds)}
    per_dom_eval = [pytrec_eval.RelevanceEvaluator(d["qrels"], set(METRICS)) for d in doms]

    from scripts.provenance import check_design_provenance, assert_int16_accumulator
    from tools.manager_checkpoint import save_manager
    provenance = check_design_provenance()

    torch.manual_seed(SEED)
    m = Manager()                  # production defaults; live_ingestion uses config epoch_threshold (5000)
    dev = m.device
    stream = pc.to(dev)

    warm_up_pipeline(m, stream[:warm_n])
    maintenance_cycle(m)
    ingested = warm_n

    def which_domains(present):
        return [e for e, (lo, hi) in enumerate(bounds) if lo < present]

    def build_routing_ctx():
        """Rebuild the entry table on the settled structure (mirrors e33 route_open_unique setup):
        entries = superclusters PLUS super-less base clusters; each entry -> its reachable base clusters."""
        active_sup_ids = list(m.top_down_map.keys())
        super_less_ids = list(m.super_less_base_cluster)
        sup_c = (m.packed_sup_centroid_matrix[torch.tensor(active_sup_ids, dtype=torch.int64, device=dev)]
                 if active_sup_ids else torch.empty((0, m.global_packed_doc_matrix.shape[1]),
                                                    dtype=m.global_packed_doc_matrix.dtype, device=dev))
        sl_c = (m.packed_base_centroid_matrix[torch.tensor(super_less_ids, dtype=torch.int64, device=dev)]
                if super_less_ids else torch.empty((0, m.global_packed_doc_matrix.shape[1]),
                                                   dtype=m.global_packed_doc_matrix.dtype, device=dev))
        entry_centroids = torch.cat([sup_c, sl_c])
        entry_pool = [m.top_down_map[s] for s in active_sup_ids] + [[b] for b in super_less_ids]
        return entry_centroids, entry_pool

    def read(pq, ctx):
        """SOFT, K=3, unique-budget routing = the proposed design (mirrors route_open_unique)."""
        entry_centroids, entry_pool = ctx
        n_entries = entry_centroids.shape[0]
        entry_ham = hamming_weight(torch.bitwise_xor(pq, entry_centroids))
        kk = min(K_OPEN, n_entries)
        chosen = torch.topk(entry_ham, kk, largest=False).indices.tolist()
        pool = []
        for e in chosen:
            pool.extend(entry_pool[e])
        children = torch.tensor(pool, dtype=torch.int64, device=dev)
        child_ham = hamming_weight(torch.bitwise_xor(pq, m.packed_base_centroid_matrix[children]))
        ranked = children[torch.argsort(child_ham)].tolist()
        opened = set()
        for c in ranked:
            cluster = m.base_cluster_list[c]
            opened.update(cluster.doc_ids_list)
            if USE_SECONDARIES:
                opened.update(cluster.secondary_doc_ids_list)
            if len(opened) >= READ_BUDGET_DOCS:
                break
        return opened

    def measure(present):
        ctx = build_routing_ctx()
        # per-domain fair nDCG (+ whole-corpus fair pooled run)
        per_dom = []
        pooled_run, pooled_qrels = {}, {}
        for e in which_domains(present):
            run = {}
            for qi, pq in enumerate(doms[e]["pq"].to(dev)):
                qg = doms[e]["qgid"][qi]
                af = doms[e]["answer_from"][qg]
                if af < 0 or af >= present:      # not answerable yet -> skip (FAIR)
                    continue
                dids = list(read(pq, ctx))
                dt = torch.tensor(dids, dtype=torch.int64, device=dev)
                dh = hamming_weight(torch.bitwise_xor(pq, m.global_packed_doc_matrix[dt]))
                sd, ix = torch.sort(dh)
                r = {pos_to_gid[p]: -float(x)
                     for p, x in zip(dt[ix][:TOP_K].tolist(), sd[:TOP_K].tolist())}
                run[qg] = r
                pooled_run[qg] = r
                pooled_qrels[qg] = doms[e]["qrels"][qg]
            if run:
                pd = per_dom_eval[e].evaluate(run)
                per_dom.append(sum(x.get("ndcg_cut_10", 0.0) for x in pd.values()) / len(run))
            else:
                per_dom.append(None)               # no answerable query for this domain yet
        # whole-corpus fair aggregate
        if pooled_run:
            ev = pytrec_eval.RelevanceEvaluator(pooled_qrels, {"ndcg_cut_10"})
            pe = ev.evaluate(pooled_run)
            whole = sum(x.get("ndcg_cut_10", 0.0) for x in pe.values()) / len(pooled_run)
        else:
            whole = None
        # self-miss over present docs
        probe = random.Random(7 + SEED).sample(range(present), min(SELF_MISS_PROBE, present))
        miss = sum(1 for did in probe if did not in read(m.global_packed_doc_matrix[did], ctx))
        return per_dom, whole, miss / max(len(probe), 1)

    # ---- probe immediately after every natural maintenance cycle -------------------------
    # live_ingestion calls maintenance_cycle() then secondary_reassignment() then resets the
    # insertion counter, so wrapping secondary_reassignment reads the fully settled state: the
    # hierarchy re-derived AND the secondaries refreshed. measure() only reads the structure and
    # uses its own local RNG, so the build stays bit-identical to a run without this probe.
    post_maintenance_results = []
    import src.utils.live_ingestion as live_ingestion_module
    original_secondary_reassignment = live_ingestion_module.secondary_reassignment

    def secondary_reassignment_then_probe(manager):
        original_secondary_reassignment(manager)
        present_now = int(manager.global_doc_count)
        per_dom, whole, sm = measure(present_now)
        post_maintenance_results.append(
            {"present": present_now, "per_dom": per_dom, "whole": whole, "self_miss": sm,
             "base_clusters": sum(1 for c in m.base_cluster_list if c is not None),
             "superclusters": len(m.top_down_map), "super_less": len(m.super_less_base_cluster),
             "insertions_since_maintenance": 0})
        print(f"  [post-maint {present_now}/{total}] whole={('%.3f' % whole) if whole else '-'} "
              f"self-miss={sm:.1%} | super-less={len(m.super_less_base_cluster)}")

    if POST_MAINT_ON:
        live_ingestion_module.secondary_reassignment = secondary_reassignment_then_probe

    # The warm-up cycle above has already run, so both arms start from the same structure.
    # Switching the cycle off from here leaves the hierarchy frozen as warm-up left it:
    # no splits, no merges, no derivation, exactly as the churn ablation of Section 4.4.
    original_maintenance_cycle = live_ingestion_module.maintenance_cycle
    if NO_MAINTENANCE:
        live_ingestion_module.maintenance_cycle = lambda manager: 0.0
        live_ingestion_module.secondary_reassignment = lambda manager: None
        print('[no-maintenance] the cycle is off for the whole stream; '
              'one repair pass runs at the end')

    results = []
    for present in ckpts:
        if present > ingested:
            live_ingestion(m, stream[ingested:present])
            ingested = present
        # NATURAL state: measure exactly what live_ingestion's flat-interval maintenance left, no force-settle
        per_dom, whole, sm = measure(present)
        results.append({"present": present, "per_dom": per_dom, "whole": whole, "self_miss": sm,
                        "base_clusters": sum(1 for c in m.base_cluster_list if c is not None),
                        "superclusters": len(m.top_down_map), "super_less": len(m.super_less_base_cluster)})
        pd_str = " | ".join(f"{doms[e]['name']}:{('%.3f'%v) if v is not None else '  -  '}"
                            for e, v in enumerate(per_dom))
        print(f"[bc {present}/{total}] whole={('%.3f'%whole) if whole else '-'} "
              f"self-miss={sm:.1%} | {pd_str}")
        if present in domain_end_names:      # inspectable structure at the end of every domain
            structure_path = STRUCTURE_EXPORT.format(domain_end_names[present])
            save_manager(m, structure_path, note=f"drift after {domain_end_names[present]} ({present} docs) | "
                                                 f"commit {provenance['commit']} | seed {SEED}")
            print(f"  saved structure -> {structure_path}")

    if POST_MAINT_ON:                      # stop probing before the FAISS stage reuses the module
        live_ingestion_module.secondary_reassignment = original_secondary_reassignment
        json.dump(post_maintenance_results, open(OUT_BC_POST, "w"))
        print(f"\npost-maintenance series: {len(post_maintenance_results)} cycles -> {OUT_BC_POST}")

    if NO_MAINTENANCE:                     # is the damage recoverable? one pass, then re-measure
        live_ingestion_module.maintenance_cycle = original_maintenance_cycle
        live_ingestion_module.secondary_reassignment = original_secondary_reassignment
        original_maintenance_cycle(m)
        original_secondary_reassignment(m)
        per_dom, whole, sm = measure(total)
        results.append({"present": total, "per_dom": per_dom, "whole": whole,
                        "self_miss": sm, "repaired": True,
                        "base_clusters": sum(1 for c in m.base_cluster_list if c is not None),
                        "superclusters": len(m.top_down_map),
                        "super_less": len(m.super_less_base_cluster)})
        print(f"[after one repair pass] whole={('%.3f' % whole) if whole else '-'} "
              f"self-miss={sm:.1%} | super-less={len(m.super_less_base_cluster)}")

    assert_int16_accumulator(m)
    os.makedirs(BENCH, exist_ok=True)
    if NO_MAINTENANCE:                     # the FAISS arms are unchanged; don't rewrite their inputs
        json.dump(results, open(OUT_BC, "w"))
        print(f"\nstage 1 done -> {OUT_BC}  (maintenance ablation; no exports rewritten)")
        return
    # exports for the FAISS stage
    np.save(DENSE_EXPORT, dc.numpy())
    np.save(PACKED_EXPORT, pc.numpy())
    for e, d in enumerate(doms):
        np.save(QDENSE_EXPORT.format(e), d["dq"].numpy())
        np.save(QPACKED_EXPORT.format(e), d["pq"].numpy())
    manifest = {"domains": [d["name"] for d in doms], "bounds": bounds, "total": total,
                "warm_up_docs": warm_n, "commit": provenance["commit"], "seed": SEED,
                "checkpoints": ckpts, "pos_to_gid": pos_to_gid,
                "queries": [{"gid": d["qgid"], "qrels": d["qrels"], "answer_from": d["answer_from"]}
                            for d in doms]}
    json.dump(manifest, open(MANIFEST, "w"))
    json.dump(results, open(OUT_BC, "w"))
    print(f"\nstage 1 done -> {OUT_BC}  (+ manifest, dense/packed exports)")


# =========================================================================================
# STAGE 2 — FAISS add-only baselines (HNSW-float, HNSW-binary, IVF), same checkpoints
# =========================================================================================
def stage_faiss():
    import numpy as np, faiss, pytrec_eval
    man = json.load(open(MANIFEST))
    bounds = man["bounds"]; pos_to_gid = man["pos_to_gid"]; ckpts = man["checkpoints"]
    dense = np.ascontiguousarray(np.load(DENSE_EXPORT).astype("float32"))
    faiss.normalize_L2(dense)
    packed = np.load(PACKED_EXPORT)                             # [N, 80] int64
    packed_u8 = np.ascontiguousarray(packed).view(np.uint8)     # [N, 640] uint8 for binary faiss
    dim = dense.shape[1]; dim_bits = packed_u8.shape[1] * 8
    dom0 = dense[bounds[0][0]:bounds[0][1]]

    def new_hnsw():
        idx = faiss.IndexHNSWFlat(dim, HNSW_M); idx.hnsw.efConstruction = EF_CONSTRUCTION
        return idx

    def new_bin_hnsw():
        idx = faiss.IndexBinaryHNSW(dim_bits, HNSW_M); idx.hnsw.efConstruction = EF_CONSTRUCTION
        return idx

    def new_ivf(train):
        nlist = max(1, min(int(IVF_NLIST_FRAC * len(train)), len(train) // 40))
        idx = faiss.IndexIVFFlat(faiss.IndexFlatIP(dim), dim, nlist, faiss.METRIC_INNER_PRODUCT)
        idx.train(train); idx.nprobe = IVF_NPROBE
        return idx

    def new_flat():
        return faiss.IndexFlatIP(dim)   # exact brute force = the assumption-free difficulty reference

    # query loaders (per domain)
    def qdense(e):
        qd = np.ascontiguousarray(np.load(QDENSE_EXPORT.format(e)).astype("float32"))
        faiss.normalize_L2(qd); return qd

    def qpacked(e):
        return np.ascontiguousarray(np.load(QPACKED_EXPORT.format(e))).view(np.uint8)

    def score(idx, present, binary):
        """per-domain fair nDCG + whole-corpus fair nDCG for one index at this checkpoint."""
        per_dom, pooled_run, pooled_qrels = [], {}, {}
        for e, (lo, hi) in enumerate(bounds):
            if lo >= present:
                per_dom.append(None); continue
            qq = qpacked(e) if binary else qdense(e)
            qrels = man["queries"][e]["qrels"]; qgid = man["queries"][e]["gid"]
            answer_from = man["queries"][e]["answer_from"]
            keep = [i for i, g in enumerate(qgid)
                    if 0 <= answer_from.get(g, -1) < present]        # FAIR filter
            if not keep:
                per_dom.append(None); continue
            _, I = idx.search(qq[keep], TOP_K)
            run = {}
            for row, qi in zip(I.tolist(), keep):
                g = qgid[qi]
                run[g] = {pos_to_gid[d]: -float(r) for r, d in enumerate(row) if 0 <= d < present}
                pooled_run[g] = run[g]; pooled_qrels[g] = qrels[g]
            ev = pytrec_eval.RelevanceEvaluator({g: qrels[g] for g in run}, {"ndcg_cut_10"})
            pe = ev.evaluate(run)
            per_dom.append(sum(x.get("ndcg_cut_10", 0.0) for x in pe.values()) / len(run))
        whole = None
        if pooled_run:
            ev = pytrec_eval.RelevanceEvaluator(pooled_qrels, {"ndcg_cut_10"})
            pe = ev.evaluate(pooled_run)
            whole = sum(x.get("ndcg_cut_10", 0.0) for x in pe.values()) / len(pooled_run)
        return per_dom, whole

    flat = new_flat(); hnsw = new_hnsw(); binh = new_bin_hnsw(); ivf = new_ivf(dom0)  # add-only; IVF trained once on dom0
    added = 0
    out = []
    arms = ("flat", "hnsw_float", "hnsw_binary", "ivf")
    for present in ckpts:
        flat.add(dense[added:present])
        hnsw.add(dense[added:present]); hnsw.hnsw.efSearch = EF_SEARCH
        binh.add(packed_u8[added:present]); binh.hnsw.efSearch = EF_SEARCH
        ivf.add(dense[added:present])
        added = present
        row = {"present": present}
        for name, idx, binary in [("flat", flat, False),
                                  ("hnsw_float", hnsw, False),
                                  ("hnsw_binary", binh, True),
                                  ("ivf", ivf, False)]:
            pd, whole = score(idx, present, binary)
            row[name] = {"per_dom": pd, "whole": whole}
        out.append(row)
        print(f"[faiss {present}] "
              + " | ".join(f"{k} whole={row[k]['whole']:.3f}" if row[k]['whole'] else f"{k} whole=-"
                           for k in arms))
    json.dump(out, open(OUT_FAISS, "w"))
    print(f"\nstage 2 done -> {OUT_FAISS}")


# =========================================================================================
# STAGE 3 — combine + plot (thesis-ready), and save the data to regenerate the figure
# =========================================================================================
def stage_plot():
    man = json.load(open(MANIFEST))
    bc = json.load(open(OUT_BC)); fa = json.load(open(OUT_FAISS))
    doms = man["domains"]; bounds = man["bounds"]; ckpts = man["checkpoints"]

    # assemble series: {arm: {"whole": [...], "per_dom": [[...] per checkpoint]}}
    series = {
        "Flat (exact)": {"whole": [r["flat"]["whole"] for r in fa],
                         "per_dom": [r["flat"]["per_dom"] for r in fa]},
        "BitConsensus": {"whole": [r["whole"] for r in bc],
                         "per_dom": [r["per_dom"] for r in bc]},
        "HNSW (float)": {"whole": [r["hnsw_float"]["whole"] for r in fa],
                         "per_dom": [r["hnsw_float"]["per_dom"] for r in fa]},
        "HNSW (binary)": {"whole": [r["hnsw_binary"]["whole"] for r in fa],
                          "per_dom": [r["hnsw_binary"]["per_dom"] for r in fa]},
        "IVF": {"whole": [r["ivf"]["whole"] for r in fa],
                "per_dom": [r["ivf"]["per_dom"] for r in fa]},
    }
    # save the regenerable data FIRST, so a missing matplotlib never wastes stages 1-2
    json.dump({"x_docs": ckpts, "domains": doms, "bounds": bounds, "series": series,
               "commit": man.get("commit"), "seed": man.get("seed"),
               "bitconsensus_self_miss": [r["self_miss"] for r in bc]},
              open(CURVE_JSON, "w"))
    print(f"saved regenerable data -> {CURVE_JSON}")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        print("matplotlib not installed -> skipping figures. Run `pip install matplotlib`,\n"
              f"  or regenerate locally from {CURVE_JSON} (same `plot` stage).")
        return

    colors = {"Flat (exact)": "#27ae60", "BitConsensus": "#c0392b", "HNSW (float)": "#2c3e50",
              "HNSW (binary)": "#7f8c8d", "IVF": "#2980b9"}
    x = [c / 1000 for c in ckpts]                          # thousands of docs
    dom_start = [b[0] / 1000 for b in bounds]              # domain boundaries for vlines

    # --- Figure 1: whole-corpus fair aggregate ---
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for arm, s in series.items():
        ax.plot(x, s["whole"], label=arm, color=colors[arm], linewidth=2, marker="o", markersize=3)
    for b in dom_start[1:]:
        ax.axvline(b, color="grey", linestyle=":", linewidth=1)
    for e, name in enumerate(doms):
        ax.text(dom_start[e], ax.get_ylim()[1], f" {name}", va="top", ha="left",
                fontsize=8, color="grey")
    ax.set_xlabel("Documents ingested (thousands)")
    ax.set_ylabel("nDCG@10 (whole-corpus, fair aggregate)")
    ax.set_title("Retrieval quality over the drift stream")
    ax.legend(frameon=False); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIG_PDF); fig.savefig(FIG_PNG, dpi=200)
    print(f"saved {FIG_PDF} / {FIG_PNG}")

    # --- Figure 2: per-domain subplots ---
    fig2, axes = plt.subplots(1, len(doms), figsize=(4 * len(doms), 3.6), sharey=True)
    if len(doms) == 1:
        axes = [axes]
    for e, name in enumerate(doms):
        axc = axes[e]
        for arm, s in series.items():
            y = [(row[e] if e < len(row) else None) for row in s["per_dom"]]
            xy = [(xi, yi) for xi, yi in zip(x, y) if yi is not None]
            if xy:
                axc.plot([p[0] for p in xy], [p[1] for p in xy],
                         label=arm, color=colors[arm], linewidth=2, marker="o", markersize=3)
        axc.set_title(f"domain: {name}"); axc.set_xlabel("Docs ingested (thousands)")
        axc.grid(alpha=0.3)
    axes[0].set_ylabel("nDCG@10 (per-domain, fair)")
    axes[-1].legend(frameon=False, fontsize=8)
    fig2.tight_layout(); fig2.savefig(FIG_PDF.replace(".pdf", "_perdomain.pdf"))
    fig2.savefig(FIG_PNG.replace(".png", "_perdomain.png"), dpi=200)
    print(f"saved {FIG_PDF.replace('.pdf', '_perdomain.pdf')}")


if __name__ == "__main__":
    if STAGE == "bitconsensus":
        stage_bitconsensus()
    elif STAGE == "faiss":
        stage_faiss()
    elif STAGE == "plot":
        stage_plot()
    else:
        print(__doc__)
        print("ERROR: first arg must be one of: bitconsensus | faiss | plot")
