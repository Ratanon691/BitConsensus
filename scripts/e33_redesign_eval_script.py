"""
STATIC EVALUATION (Chapter 4.2): structure, reachability, retrieval quality and cost of one
BitConsensus build, with the FINAL PROPOSED DESIGN at its operating point.

BUILD (natural production behaviour, nothing extra):
  warm_up_pipeline on the first 40% -> maintenance_cycle -> stream the rest exactly like
  live_ingestion (doc_routing per doc; every epoch_threshold docs from src/config.py:
  maintenance_cycle + secondary_reassignment). No forced settle and no flush at the end: the index
  is measured in the state production would leave it. The stream is instrumented only for timing.

RETRIEVAL = the proposed design (Chapter 3.7), budget-matched:
  1. entry points: the query is compared (Hamming) against every supercluster centroid AND every
     super-less base-cluster centroid; the K nearest are opened (K=3 at the operating point).
  2. an opened supercluster contributes all of its child base clusters; an opened super-less base
     cluster contributes itself.
  3. those base clusters are ranked by centroid Hamming distance and opened nearest-first,
     accumulating DEDUPLICATED primary + secondary documents until the scan budget (5000) is reached
     (the cluster that crosses the budget is opened whole, so the real scan is reported).
  4. the gathered documents are ranked by Hamming distance to the query.
  The HARD row (primary documents only, no secondaries) is an explicit ABLATION, never the headline.

REPORTS:
  PROVENANCE          : src commit + checks that the final design fixes are present (stops on stale src).
  STRUCTURE           : #base clusters, #superclusters, super sizes, #super-less, conservation.
  INGESTION PERF      : routing latency/doc (+ early-vs-late scaling), maintenance-cycle cost.
  QUERY-LESS STRUCTURE: neighbor-capture@10 (+lift), relevant-pair co-location (+lift), silhouette margin.
  SELF-MISS           : route each sampled doc by its own vector; a miss = the doc is not in the scanned
                        set. Proposed design (soft) with super-less / in-super breakdown, hard ablation.
  RETRIEVAL QUALITY   : nDCG@10 / Recall@100 / MRR@10 vs qrels, % of the exhaustive binary ceiling,
                        docs actually scanned per query. Soft (headline) + hard (ablation).
  RETRIEVAL LATENCY   : proposed design (soft), mean/p50/p95/p99 + throughput.
  RESULT FILE         : bench_tmp/static_s<seed>.json (every number above + provenance), for the
                        3-seed mean ± std in Table 4.3.

Run on JupyterHub (GPU, one process), one command per seed:
  python -m scripts.e33_redesign_eval_script \
     --data=cqa:dataset/cqadupstack/android,dataset/cqadupstack/english,dataset/cqadupstack/gaming \
     --n=100000 --seed=0
  # optional: sweep entry points for a sensitivity table (the headline stays K=3):  --open-supers=1,3,9
  # quick local smoke (no qrels):  python -m scripts.e33_redesign_eval_script --data=agnews --n=8000
"""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
import sys
import json
import time
import random
import torch

from src.config import D, device, secondary_margin, secondary_cap, epoch_threshold
from src.utils.bitops import hamming_weight
from scripts.provenance import check_design_provenance, assert_int16_accumulator

OPEN_SUPERS_DEFAULT = "3"            # operating point: 3 entry points
BUDGET_DEFAULT = 5000                # operating point: 5000-doc scan budget
NDCG_METRICS = {"ndcg_cut_10", "recall_100", "recip_rank"}
KNN_K = 10                           # neighbor-capture: each doc's true 10-NN
HAMMING_BUDGET_BYTES = 256_000_000   # cap the broadcast Hamming intermediate (~256 MB) so 100k doesn't OOM
LATENCY_SAMPLE = 500                 # queries timed for the latency table


def sync():
    """Wait for async GPU work so wall-clock timing is real (CUDA/MPS ops are lazy)."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def average(values):
    return sum(values) / len(values) if values else 0.0


def percentile(values, p):
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(p / 100.0 * len(ordered)))]


def get_arg(flag, default=None):
    return next((a.split("=", 1)[1] for a in sys.argv if a.startswith(flag + "=")), default)


data_spec = get_arg("--data", "agnews")
target_n = int(get_arg("--n", "8000"))
load_path = get_arg("--load", None)
save_path = get_arg("--save", None)
sample_size = int(get_arg("--sample", "3000"))
seed = int(get_arg("--seed", "0"))
budget_docs = int(get_arg("--budget", str(BUDGET_DEFAULT)))
open_supers_list = [int(x) for x in get_arg("--open-supers", OPEN_SUPERS_DEFAULT).split(",")]

provenance = check_design_provenance()
print(f"operating point: open-supers={open_supers_list} budget={budget_docs} routing=SOFT (primary+secondary) | seed={seed}\n")
results = {"provenance": provenance, "seed": seed, "data": data_spec, "budget": budget_docs,
           "open_supers": open_supers_list}


# ------------------------------------------------------------------ data loading
def load_corpus_and_queries(spec, n):
    """Returns packed_corpus [<=n, PACKED_DIM], and (query_packed, query_ids, qrels,
    pos_to_docid) if qrels exist else Nones."""
    if spec == "agnews":
        packed = torch.load("dataset/AG_news/packed_10k.pt", weights_only=True)
        if isinstance(packed, dict):
            packed = packed.get("packed", next(iter(packed.values())))
        return packed[:n], None, None, None, None

    if spec.startswith("cqa:"):
        from scripts.beir_data import load_beir
        dirs = spec[4:].split(",")
        packed_corpus = torch.cat([torch.load(f"{d}/packed_corpus.pt", weights_only=True) for d in dirs])[:n]
        pos_to_docid, query_ids, qrels, packed_query_parts = [], [], {}, []
        for d in dirs:
            name = d.rstrip("/").split("/")[-1]
            ids = json.load(open(f"{d}/sample_ids.json"))
            corpus_ids, qids = ids["corpus_ids"], ids["query_ids"]
            packed_q = torch.load(f"{d}/packed_queries.pt", weights_only=True)
            _, _, _, _, qrels_raw = load_beir(d)
            pos_to_docid.extend(f"{name}:{cid}" for cid in corpus_ids)
            qid_row = {q: i for i, q in enumerate(qids)}
            for q in qids:
                if q in qrels_raw:
                    global_query_id = f"{name}:{q}"
                    query_ids.append(global_query_id)
                    packed_query_parts.append(packed_q[qid_row[q]].unsqueeze(0))
                    qrels[global_query_id] = {f"{name}:{dd}": s for dd, s in qrels_raw[q].items()}
        # pos_to_docid was built over the FULL corpus order; truncate to the n we actually built
        pos_to_docid = pos_to_docid[:packed_corpus.shape[0]]
        return packed_corpus, torch.cat(packed_query_parts), query_ids, qrels, pos_to_docid

    raise SystemExit(f"unknown --data={spec} (use agnews or cqa:dir1,dir2,...)")


# ------------------------------------------------------------------ build / load
def build_index(packed_corpus):
    """Production build, instrumented for timing only. The stream loop is live_ingestion line for line."""
    from src.manager import Manager
    from src.utils.warm_up_func import warm_up_pipeline
    from src.utils.maintenance_func import maintenance_cycle, secondary_reassignment
    from src.utils.live_ingestion import doc_routing
    torch.manual_seed(seed)                       # pins the only unseeded source (db-FPA sampling)
    packed_on_device = packed_corpus.to(device)
    warmup_count = int(0.4 * packed_on_device.shape[0])
    manager = Manager()
    print(f"building index (warm-up {warmup_count} -> maintenance -> stream "
          f"{packed_on_device.shape[0] - warmup_count}, flat interval {epoch_threshold}) on {device}...")
    warm_up_pipeline(manager, packed_on_device[:warmup_count])
    maintenance_cycle(manager)

    routing_ms, maintenance_ms = [], []
    for packed_doc in packed_on_device[warmup_count:]:
        if manager.free_doc_idx:
            doc_id = manager.free_doc_idx.pop()
            manager.global_packed_doc_matrix[doc_id] = packed_doc
        else:
            manager.resize_buffer()
            manager.global_packed_doc_matrix[manager.global_doc_count] = packed_doc
            doc_id = manager.global_doc_count
            manager.global_doc_count += 1
        sync(); start = time.perf_counter()
        doc_routing(manager, packed_doc, doc_id)
        sync(); routing_ms.append((time.perf_counter() - start) * 1000.0)
        manager.doc_insertion += 1
        if manager.doc_insertion >= epoch_threshold:
            sync(); start = time.perf_counter()
            maintenance_cycle(manager)
            secondary_reassignment(manager)
            manager.doc_insertion = 0
            sync(); maintenance_ms.append((time.perf_counter() - start) * 1000.0)
    # NATURAL end state: no end-of-build flush -- measure exactly what production would see
    return manager, routing_ms, maintenance_ms


if load_path:
    from tools.manager_checkpoint import load_manager
    print(f"loading manager from {load_path} (no rebuild) -- valid ONLY if built by commit {provenance['commit']}")
    manager = load_manager(load_path, device=device)
    routing_ms, maintenance_ms = None, None
    built_n = int(manager.global_doc_count)
    packed_corpus, query_packed, query_ids, qrels, pos_to_docid = load_corpus_and_queries(data_spec, built_n)
    if pos_to_docid is not None and len(pos_to_docid) < built_n:
        print(f"  WARNING: corpus has only {len(pos_to_docid)} docs but checkpoint built {built_n} -- nDCG unreliable.")
else:
    packed_corpus, query_packed, query_ids, qrels, pos_to_docid = load_corpus_and_queries(data_spec, target_n)
    print(f"data={data_spec} | corpus loaded {tuple(packed_corpus.shape)} | device={device}")
    manager, routing_ms, maintenance_ms = build_index(packed_corpus)
    if save_path:
        from tools.manager_checkpoint import save_manager
        save_manager(manager, save_path, note=f"{data_spec} N={int(manager.global_doc_count)} commit={provenance['commit']} seed={seed}")
        print(f"saved -> {save_path}")
assert_int16_accumulator(manager)

N = int(manager.global_doc_count)


# ------------------------------------------------------------------ structure map
def active_base_ids(m):
    return [b for b in range(m.max_base_cluster_idx)
            if m.base_cluster_list[b] is not None and int(m.base_doc_count_tensor[b]) > 0]


base_ids = active_base_ids(manager)
sizes = sorted((len(manager.base_cluster_list[b].doc_ids_list) for b in base_ids), reverse=True)
super_sizes = sorted((len(v) for v in manager.top_down_map.values()), reverse=True)
super_less_set = set(manager.super_less_base_cluster)
docs_in_clusters = sum(sizes)

print("\n================ STRUCTURE ================")
print(f"docs built:            {N}")
print(f"base clusters:         {len(base_ids)}   (sizes: max {sizes[0] if sizes else 0} / median {sizes[len(sizes)//2] if sizes else 0})")
print(f"superclusters:         {len(manager.top_down_map)}   (base-children per super: {super_sizes})")
print(f"super-less bases:      {len(super_less_set)}   (created since the last derive)")
print(f"conservation:          {docs_in_clusters}/{N} docs in clusters ({'OK' if docs_in_clusters == N else 'MISMATCH'})")
results["structure"] = {"docs": N, "base_clusters": len(base_ids), "largest_cluster": sizes[0] if sizes else 0,
                        "median_cluster": sizes[len(sizes)//2] if sizes else 0, "superclusters": len(manager.top_down_map),
                        "super_sizes": super_sizes, "super_less": len(super_less_set),
                        "conservation_ok": docs_in_clusters == N}


# ------------------------------------------------------------------ ingestion perf
if routing_ms:
    print("\n================ INGESTION PERF (streaming build; unoptimized research code) ================")
    early = routing_ms[:max(1, len(routing_ms) // 10)]
    late = routing_ms[-max(1, len(routing_ms) // 10):]
    print(f"routing latency/doc:  mean {average(routing_ms):.2f} ms  |  p50 {percentile(routing_ms,50):.2f}  "
          f"p95 {percentile(routing_ms,95):.2f}  p99 {percentile(routing_ms,99):.2f}")
    print(f"routing scaling:      first-10% {average(early):.2f} ms/doc  ->  last-10% {average(late):.2f} ms/doc  "
          f"({average(late)/max(average(early),1e-9):.1f}x)  <- global routing is O(#base)")
    print(f"routing throughput:   {1000.0/max(average(routing_ms),1e-9):.0f} docs/sec (routing only)")
    results["ingestion"] = {"routing_ms_mean": average(routing_ms), "routing_ms_p99": percentile(routing_ms, 99),
                            "routing_ms_first10": average(early), "routing_ms_last10": average(late)}
    if maintenance_ms:
        stream_total = sum(routing_ms) + sum(maintenance_ms)
        print(f"maintenance (incl. secondary reassignment): {len(maintenance_ms)} cycles  |  mean {average(maintenance_ms):.0f} ms  "
              f"max {max(maintenance_ms):.0f} ms  total {sum(maintenance_ms)/1000.0:.1f} s  "
              f"({sum(maintenance_ms)/max(stream_total,1e-9):.0%} of stream wall-time)")
        results["ingestion"].update(maintenance_cycles=len(maintenance_ms), maintenance_ms_mean=average(maintenance_ms),
                                    maintenance_ms_max=max(maintenance_ms),
                                    maintenance_share=sum(maintenance_ms) / max(stream_total, 1e-9))
else:
    print("\n(ingestion perf: N/A -- loaded a checkpoint, so no build was timed this run)")


# doc position -> primary base id
pos_to_base = {}
for b in base_ids:
    for doc_pos in manager.base_cluster_list[b].doc_ids_list:
        pos_to_base[doc_pos] = b


# ------------------------------------------------------------------ query-less structure metrics
def structure_quality():
    docs_packed = manager.global_packed_doc_matrix[:N]
    doc_to_cluster = torch.full((N,), -1, dtype=torch.int64, device=device)
    for pos, b in pos_to_base.items():
        if pos < N:
            doc_to_cluster[pos] = b
    total = sum(sizes)
    expected_pair_share = sum(s * (s - 1) for s in sizes) / max(total * (total - 1), 1)  # random co-location baseline
    packed_width = docs_packed.shape[1]
    knn_chunk = max(1, min(256, HAMMING_BUDGET_BYTES // (max(N, 1) * packed_width * 8)))
    silhouette_chunk = max(1, min(256, HAMMING_BUDGET_BYTES // (max(len(base_ids), 1) * packed_width * 8)))
    measurement_generator = torch.Generator(device="cpu").manual_seed(seed)   # own RNG: measurement never touches build RNG
    sample = torch.randperm(N, generator=measurement_generator)[:min(sample_size, N)].to(device)

    # neighbor-capture@10: of each doc's true 10 nearest, how many share its cluster
    capture_hits = capture_total = 0
    for s in range(0, len(sample), knn_chunk):
        idx = sample[s:s + knn_chunk]
        distance_matrix = hamming_weight(torch.bitwise_xor(docs_packed[idx].unsqueeze(1), docs_packed.unsqueeze(0)))
        for row, doc_pos in enumerate(idx.tolist()):
            distance_matrix[row, doc_pos] = D + 1                  # exclude self
        knn = torch.topk(distance_matrix, KNN_K, largest=False).indices
        own = doc_to_cluster[idx].unsqueeze(1)
        hit = (doc_to_cluster[knn] == own) & (own >= 0)
        capture_hits += int(hit.sum()); capture_total += hit.numel()
    capture = capture_hits / max(capture_total, 1)

    # relevant-pair co-location: fraction of qrels-relevant doc pairs that land in the same cluster
    coloc = coloc_lift = None
    if pos_to_docid is not None and qrels:
        docid_to_pos = {d: i for i, d in enumerate(pos_to_docid)}
        coloc_hits = coloc_total = 0
        for _q, rels in qrels.items():
            positions = [docid_to_pos[d] for d, score in rels.items()
                         if score > 0 and d in docid_to_pos and docid_to_pos[d] < N]
            for i in range(len(positions)):
                for j in range(i + 1, len(positions)):
                    coloc_total += 1
                    if doc_to_cluster[positions[i]] == doc_to_cluster[positions[j]] and doc_to_cluster[positions[i]] >= 0:
                        coloc_hits += 1
        coloc = coloc_hits / max(coloc_total, 1)
        coloc_lift = coloc / max(expected_pair_share, 1e-9)

    # silhouette margin: (nearest-foreign-centroid - own-centroid) / D, averaged (positive = right side)
    centroids = manager.packed_base_centroid_matrix[torch.tensor(base_ids, dtype=torch.int64, device=device)]
    local_of = {int(c): i for i, c in enumerate(base_ids)}
    margins = []
    for s in range(0, len(sample), silhouette_chunk):
        idx = sample[s:s + silhouette_chunk]
        distance_matrix = hamming_weight(torch.bitwise_xor(docs_packed[idx].unsqueeze(1), centroids.unsqueeze(0))).float()
        own_local = torch.tensor([local_of.get(int(doc_to_cluster[i]), 0) for i in idx.tolist()], device=device)
        own_distance = distance_matrix.gather(1, own_local.unsqueeze(1)).squeeze(1)
        distance_matrix.scatter_(1, own_local.unsqueeze(1), float(D + 1))
        foreign_distance = distance_matrix.min(dim=1).values
        margins.append(((foreign_distance - own_distance) / D).cpu())
    margin = torch.cat(margins)

    print("\n================ QUERY-LESS STRUCTURE (geometry only) ================")
    print(f"neighbor-capture@{KNN_K}:  {capture:.3f}   (lift {capture/max(expected_pair_share,1e-9):.1f}x vs random)")
    print(f"pair co-location:      {coloc:.3f}   (lift {coloc_lift:.1f}x)" if coloc is not None else "pair co-location:      n/a (needs qrels)")
    print(f"silhouette margin:     {margin.mean():+.4f}   ({(margin>0).float().mean():.0%} on the right side)")
    results["query_less"] = {"capture": capture, "capture_lift": capture / max(expected_pair_share, 1e-9),
                             "coloc": coloc, "coloc_lift": coloc_lift, "silhouette_margin": float(margin.mean()),
                             "silhouette_right_side": float((margin > 0).float().mean())}


# ------------------------------------------------------------------ the proposed retrieval route
active_super_ids = list(manager.top_down_map.keys())
super_less_ids = list(manager.super_less_base_cluster)
packed_width = manager.global_packed_doc_matrix.shape[1]
packed_dtype = manager.global_packed_doc_matrix.dtype
super_centroids = (manager.packed_sup_centroid_matrix[torch.tensor(active_super_ids, dtype=torch.int64, device=device)]
                   if active_super_ids else torch.empty((0, packed_width), dtype=packed_dtype, device=device))
super_less_centroids = (manager.packed_base_centroid_matrix[torch.tensor(super_less_ids, dtype=torch.int64, device=device)]
                        if super_less_ids else torch.empty((0, packed_width), dtype=packed_dtype, device=device))
entry_centroids = torch.cat([super_centroids, super_less_centroids])
# base clusters reachable through each entry: a supercluster -> its children; a super-less base -> itself
entry_children = [manager.top_down_map[s] for s in active_super_ids] + [[b] for b in super_less_ids]
number_of_entries = entry_centroids.shape[0]


def route_open(packed_query_vec, open_supers, budget, use_secondaries=True):
    """Doc positions scanned for one query. use_secondaries=True is the proposed design (SOFT);
    False is the primary-only HARD ablation. Budget counts UNIQUE documents."""
    entry_distance = hamming_weight(torch.bitwise_xor(packed_query_vec, entry_centroids))
    chosen = torch.topk(entry_distance, min(open_supers, number_of_entries), largest=False).indices.tolist()
    candidate_clusters = []
    for entry in chosen:
        candidate_clusters.extend(entry_children[entry])
    candidate_tensor = torch.tensor(candidate_clusters, dtype=torch.int64, device=device)
    cluster_distance = hamming_weight(torch.bitwise_xor(packed_query_vec, manager.packed_base_centroid_matrix[candidate_tensor]))
    opened = set()
    for cluster_id in candidate_tensor[torch.argsort(cluster_distance)].tolist():
        cluster = manager.base_cluster_list[cluster_id]
        opened.update(cluster.doc_ids_list)
        if use_secondaries:
            opened.update(cluster.secondary_doc_ids_list)
        if len(opened) >= budget:
            break
    return opened


# ------------------------------------------------------------------ self-miss
def self_miss_sweep(open_supers_values, budget):
    sample_positions = random.Random(42).sample(list(pos_to_base.keys()), min(sample_size, len(pos_to_base)))
    sampled_super_less = [pos_to_base[p] in super_less_set for p in sample_positions]
    self_queries = manager.global_packed_doc_matrix[torch.tensor(sample_positions, dtype=torch.int64, device=device)]

    print("\n================ SELF-MISS (route each doc by its own vector) ================")
    print(f"(budget {budget} unique docs; entries = superclusters + super-less bases, {number_of_entries} available)")
    print(f"{'open-supers':>11} | {'SOFT self-miss':>14} | {'super-less miss':>15} | {'in-super miss':>13} | {'scanned/q':>9} || {'HARD self-miss (ablation)':>25}")
    results["self_miss"] = {}
    for open_supers in open_supers_values:
        soft_miss = hard_miss = super_less_miss = super_less_total = in_super_miss = in_super_total = scanned = 0
        for i, pos in enumerate(sample_positions):
            opened = route_open(self_queries[i], open_supers, budget, use_secondaries=True)
            scanned += len(opened)
            hit = pos in opened
            soft_miss += not hit
            if sampled_super_less[i]:
                super_less_total += 1; super_less_miss += not hit
            else:
                in_super_total += 1; in_super_miss += not hit
            hard_miss += pos not in route_open(self_queries[i], open_supers, budget, use_secondaries=False)
        n = len(sample_positions)
        super_less_text = f"{super_less_miss/super_less_total:.1%}" if super_less_total else "n/a"
        in_super_text = f"{in_super_miss/in_super_total:.1%}" if in_super_total else "n/a"
        print(f"{open_supers:>11} | {soft_miss/n:>14.1%} | {super_less_text:>15} | {in_super_text:>13} | {scanned/n:>9.0f} || {hard_miss/n:>25.1%}")
        results["self_miss"][open_supers] = {"soft": soft_miss / n, "hard": hard_miss / n, "scanned_per_query": scanned / n,
                                             "super_less_sampled": super_less_total}
    print(f"(sampled {len(sample_positions)} docs; super-less among them: {sum(sampled_super_less)})")


# ------------------------------------------------------------------ retrieval quality vs qrels
def score_run(run):
    import pytrec_eval
    evaluation = pytrec_eval.RelevanceEvaluator(qrels, NDCG_METRICS).evaluate(run)
    count = max(len(evaluation), 1)
    return (sum(r["ndcg_cut_10"] for r in evaluation.values()) / count,
            sum(r["recall_100"] for r in evaluation.values()) / count,
            sum(r["recip_rank"] for r in evaluation.values()) / count)


def ranked_run(query_vectors, open_supers, budget, use_secondaries):
    run, scanned = {}, 0
    for query_index, query_id in enumerate(query_ids):
        opened = route_open(query_vectors[query_index], open_supers, budget, use_secondaries)
        scanned += len(opened)
        opened_tensor = torch.tensor(list(opened), dtype=torch.int64, device=device)
        distance = hamming_weight(torch.bitwise_xor(query_vectors[query_index], manager.global_packed_doc_matrix[opened_tensor]))
        sorted_distance, sorted_index = torch.sort(distance)
        run[query_id] = {pos_to_docid[p]: float(-d) for p, d in
                         zip(opened_tensor[sorted_index][:100].tolist(), sorted_distance[:100].tolist())}
    return run, scanned / max(len(query_ids), 1)


def retrieval_quality_sweep(open_supers_values, budget):
    query_vectors = query_packed.to(device)
    all_docs = manager.global_packed_doc_matrix[:N]
    ceiling_run = {}
    for query_index, query_id in enumerate(query_ids):
        distance = hamming_weight(torch.bitwise_xor(query_vectors[query_index], all_docs))
        order = torch.argsort(distance)[:100]
        ceiling_run[query_id] = {pos_to_docid[p.item()]: float(-distance[p].item()) for p in order}
    ceiling_ndcg, ceiling_recall, ceiling_mrr = score_run(ceiling_run)

    secondary_rows = manager.secondary_base_idx_tensor[:N]
    secondaries_per_doc = float((secondary_rows != -1).sum().item()) / max(N, 1)
    share_with_secondary = float((secondary_rows != -1).any(dim=1).sum().item()) / max(N, 1)

    print("\n================ RETRIEVAL QUALITY (nDCG@10 / Recall@100 / MRR@10 vs qrels) ================")
    print(f"({len(query_ids)} judged queries | budget {budget} unique docs | secondaries: {secondaries_per_doc:.2f}/doc, "
          f"{share_with_secondary:.1%} of docs have >=1 (margin {secondary_margin}, cap {secondary_cap}))")
    print(f"exhaustive binary ceiling (100% scan):  nDCG@10 {ceiling_ndcg:.3f}   Recall@100 {ceiling_recall:.3f}   MRR@10 {ceiling_mrr:.3f}")
    print(f"{'open-supers':>11} | {'routing':<17} | {'scanned/q':>9} | {'nDCG@10':>8} | {'Recall@100':>10} | {'MRR@10':>7} | {'% ceiling':>9}")
    results["ceiling"] = {"ndcg": ceiling_ndcg, "recall": ceiling_recall, "mrr": ceiling_mrr}
    results["secondaries_per_doc"] = secondaries_per_doc
    results["share_with_secondary"] = share_with_secondary
    results["quality"] = {}
    for open_supers in open_supers_values:
        results["quality"][open_supers] = {}
        for use_secondaries, label in ((True, "SOFT (proposed)"), (False, "hard (ablation)")):
            run, scanned = ranked_run(query_vectors, open_supers, budget, use_secondaries)
            ndcg, recall, mrr = score_run(run)
            print(f"{open_supers:>11} | {label:<17} | {scanned:>9.0f} | {ndcg:>8.3f} | {recall:>10.3f} | {mrr:>7.3f} | {ndcg/ceiling_ndcg:>8.1%}")
            results["quality"][open_supers]["soft" if use_secondaries else "hard"] = {
                "ndcg": ndcg, "recall": recall, "mrr": mrr, "percent_of_ceiling": ndcg / ceiling_ndcg,
                "scanned_per_query": scanned}


# ------------------------------------------------------------------ retrieval latency (proposed design)
def retrieval_latency(queries_packed, open_supers_values, budget, label):
    print(f"\n================ RETRIEVAL LATENCY ({label}, SOFT = proposed design) ================")
    print("(route + doc ranking per query; unoptimized loop -> absolute numbers pessimistic, trends real)")
    print(f"{'open-supers':>11} | {'mean ms/q':>10} | {'p50':>7} | {'p95':>7} | {'p99':>7} | {'queries/sec':>12}")
    queries_on_device = queries_packed.to(device)
    results["latency"] = {}
    for open_supers in open_supers_values:
        route_open(queries_on_device[0], open_supers, budget)          # warm-up (kernels/caches)
        per_query_ms = []
        sync(); start_all = time.perf_counter()
        for query_index in range(queries_on_device.shape[0]):
            sync(); start = time.perf_counter()
            opened = route_open(queries_on_device[query_index], open_supers, budget)
            opened_tensor = torch.tensor(list(opened), dtype=torch.int64, device=device)
            distance = hamming_weight(torch.bitwise_xor(queries_on_device[query_index], manager.global_packed_doc_matrix[opened_tensor]))
            torch.sort(distance)
            sync(); per_query_ms.append((time.perf_counter() - start) * 1000.0)
        total = time.perf_counter() - start_all
        print(f"{open_supers:>11} | {average(per_query_ms):>10.2f} | {percentile(per_query_ms,50):>7.1f} | "
              f"{percentile(per_query_ms,95):>7.1f} | {percentile(per_query_ms,99):>7.1f} | {queries_on_device.shape[0]/max(total,1e-9):>12.0f}")
        results["latency"][open_supers] = {"mean_ms": average(per_query_ms), "p99_ms": percentile(per_query_ms, 99),
                                           "queries_per_second": queries_on_device.shape[0] / max(total, 1e-9)}


structure_quality()
self_miss_sweep(open_supers_list, budget_docs)

if qrels:
    shuffled = list(range(query_packed.shape[0])); random.Random(7).shuffle(shuffled)
    retrieval_latency(query_packed[shuffled[:LATENCY_SAMPLE]], open_supers_list, budget_docs,
                      f"judged queries, sample {min(LATENCY_SAMPLE, query_packed.shape[0])}")
    retrieval_quality_sweep(open_supers_list, budget_docs)
else:
    sampled = random.Random(7).sample(list(pos_to_base.keys()), min(LATENCY_SAMPLE, len(pos_to_base)))
    retrieval_latency(manager.global_packed_doc_matrix[torch.tensor(sampled, dtype=torch.int64, device=device)],
                      open_supers_list, budget_docs, f"self-query sample {len(sampled)}")
    print("\n(no qrels for this dataset -> skipping nDCG/recall; run --data=cqa:... for retrieval quality)")

os.makedirs("bench_tmp", exist_ok=True)
result_path = f"bench_tmp/static_s{seed}.json"
json.dump(results, open(result_path, "w"), indent=1, default=str)
print(f"\nsaved results -> {result_path}")
print("done.")
