"""
Shared measurement path for the Chapter 4.6 ablation scripts.

Every ablation runs its own script, but they must all BUILD and MEASURE identically or their numbers
cannot be placed side by side, so the build loop and the metrics live here once. This mirrors
`e33_redesign_eval_script.py` exactly: production build (warm-up on 40% -> maintenance_cycle ->
flat-interval stream at `epoch_threshold`, natural end state), and retrieval at the operating point
(K entry points over superclusters UNION super-less base clusters, SOFT primary+secondary pooling,
budget counted in unique documents, Hamming ranking of the gathered documents).

An ablation script imports these helpers, applies its own script-side patch (src/ is never modified),
and reports the same metric set:
    structure        : base clusters, superclusters, super-less clusters, largest cluster, conservation
    reachability     : self-miss over a fixed 3,000-document sample (seed 42, as in the static eval)
    retrieval quality: nDCG@10 / Recall@100 / MRR@10, the exhaustive binary ceiling, documents scanned
    build cost       : per-document routing latency, per-cycle maintenance latency, total build seconds
"""
import json
import os
import random
import time

import torch

from src.config import D, device, epoch_threshold
from src.utils.bitops import hamming_weight

NDCG_METRICS = {"ndcg_cut_10", "recall_100", "recip_rank"}
SELF_MISS_SAMPLE = 3000
SELF_MISS_SEED = 42


def sync():
    """Wait for async GPU work so wall-clock timings are real."""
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


# ---------------------------------------------------------------- data
def load_corpus_and_queries(spec, n):
    """Returns (packed_corpus, query_packed, query_ids, qrels, pos_to_docid); the last four are None without qrels."""
    if spec == "agnews":
        packed = torch.load("dataset/AG_news/packed_10k.pt", weights_only=True)
        if isinstance(packed, dict):
            packed = packed.get("packed", next(iter(packed.values())))
        return packed[:n], None, None, None, None
    from scripts.beir_data import load_beir
    if spec.startswith("cqa:"):
        dirs = spec[4:].split(",")
    elif "/" in spec or spec in ("quora", "scifact"):
        dirs = [spec if spec.startswith("dataset/") else f"dataset/{spec}"]
    else:
        raise SystemExit(f"unknown --data={spec} (use agnews or cqa:dir1,dir2,...)")
    packed_corpus = torch.cat([torch.load(f"{d}/packed_corpus.pt", weights_only=True) for d in dirs])[:n]
    pos_to_docid, query_ids, qrels, packed_query_parts = [], [], {}, []
    for d in dirs:
        name = d.rstrip("/").split("/")[-1]
        packed_queries = torch.load(f"{d}/packed_queries.pt", weights_only=True)
        if os.path.exists(f"{d}/sample_ids.json"):
            # the sample fixes both orders, so only the judgements are still needed -- read them
            # directly rather than through load_beir, which would also parse the whole corpus file
            ids, qrels_raw = json.load(open(f"{d}/sample_ids.json")), {}
            with open(f"{d}/qrels/test.tsv") as qrels_file:
                next(qrels_file)
                for line in qrels_file:
                    query_id, document_id, score = line.strip().split("\t")
                    qrels_raw.setdefault(query_id, {})[document_id] = int(score)
        else:
            # no sampling for this corpus: the packed tensors are the full corpus / judged-query order
            corpus_ids, _, judged_query_ids, _, qrels_raw = load_beir(d)
            ids = {"corpus_ids": corpus_ids, "query_ids": judged_query_ids}
        pos_to_docid.extend(f"{name}:{corpus_id}" for corpus_id in ids["corpus_ids"])
        for row, query_id in enumerate(ids["query_ids"]):
            if query_id in qrels_raw:
                global_query_id = f"{name}:{query_id}"
                query_ids.append(global_query_id)
                packed_query_parts.append(packed_queries[row].unsqueeze(0))
                qrels[global_query_id] = {f"{name}:{doc}": score for doc, score in qrels_raw[query_id].items()}
    pos_to_docid = pos_to_docid[:packed_corpus.shape[0]]
    return packed_corpus, torch.cat(packed_query_parts), query_ids, qrels, pos_to_docid


# ---------------------------------------------------------------- build (production path, instrumented)
def build_index(packed_corpus, seed, after_cycle=None):
    """Warm-up on 40% -> maintenance_cycle -> flat-interval stream, exactly as live_ingestion does.
    Returns (manager, cost) where cost carries routing / maintenance / build timings.

    `after_cycle(manager, cycle_number)` is called once after every maintenance cycle; whatever dict it
    returns is appended to cost["trace"], so a script can follow the structure as the build proceeds
    without changing the build itself."""
    from src.manager import Manager
    from src.utils.warm_up_func import warm_up_pipeline
    from src.utils.maintenance_func import maintenance_cycle, secondary_reassignment
    from src.utils.live_ingestion import doc_routing

    torch.manual_seed(seed)                      # pins db-FPA sampling, the engine's only unseeded source
    packed_on_device = packed_corpus.to(device)
    warmup_count = int(0.4 * packed_on_device.shape[0])
    manager = Manager()
    print(f"building on {device}: warm-up {warmup_count} -> maintenance -> stream "
          f"{packed_on_device.shape[0] - warmup_count} (flat interval {epoch_threshold}) ...", flush=True)

    sync(); build_start = time.perf_counter()
    warm_up_pipeline(manager, packed_on_device[:warmup_count])
    maintenance_cycle(manager)
    sync(); warmup_seconds = time.perf_counter() - build_start

    routing_ms, maintenance_ms, trace = [], [], []
    interval_start = 0                                 # first routing sample since the last cycle
    if after_cycle is not None:
        trace.append(after_cycle(manager, 0))          # the warm-up cycle, before the stream starts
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
            if after_cycle is not None:
                row = after_cycle(manager, len(maintenance_ms))
                # mean routing latency over the documents ingested since the previous cycle, so the
                # trace pairs each cluster count with the cost of routing at that structure size
                row["routing_ms_interval"] = average(routing_ms[interval_start:])
                interval_start = len(routing_ms)
                trace.append(row)
    sync()
    build_seconds = time.perf_counter() - build_start          # NATURAL end state: no flush, no settle
    tenth = max(1, len(routing_ms) // 10)
    cost = {"build_seconds": build_seconds, "warmup_seconds": warmup_seconds,
            "routing_ms_mean": average(routing_ms), "routing_ms_p99": percentile(routing_ms, 99),
            "routing_ms_first10": average(routing_ms[:tenth]), "routing_ms_last10": average(routing_ms[-tenth:]),
            "maintenance_cycles": len(maintenance_ms), "maintenance_seconds_mean": average(maintenance_ms) / 1000.0,
            "maintenance_seconds_max": max(maintenance_ms, default=0) / 1000.0, "trace": trace}
    print(f"  build done in {build_seconds:.1f} s "
          f"({cost['maintenance_cycles']} maintenance cycles, routing {cost['routing_ms_mean']:.2f} ms/doc)", flush=True)
    return manager, cost


# ---------------------------------------------------------------- the proposed retrieval route
def active_base_ids(manager):
    return [b for b in range(manager.max_base_cluster_idx)
            if manager.base_cluster_list[b] is not None and int(manager.base_doc_count_tensor[b]) > 0]


def route_context(manager):
    """Entry table: supercluster centroids UNION super-less base centroids, with each entry's child clusters."""
    super_ids = list(manager.top_down_map.keys())
    super_less_ids = list(manager.super_less_base_cluster)
    width, dtype = manager.global_packed_doc_matrix.shape[1], manager.global_packed_doc_matrix.dtype
    super_centroids = (manager.packed_sup_centroid_matrix[torch.tensor(super_ids, dtype=torch.int64, device=device)]
                       if super_ids else torch.empty((0, width), dtype=dtype, device=device))
    super_less_centroids = (manager.packed_base_centroid_matrix[torch.tensor(super_less_ids, dtype=torch.int64, device=device)]
                            if super_less_ids else torch.empty((0, width), dtype=dtype, device=device))
    entry_children = [manager.top_down_map[s] for s in super_ids] + [[b] for b in super_less_ids]
    return torch.cat([super_centroids, super_less_centroids]), entry_children


def route_open_budgets(manager, context, query_vector, open_supers, budgets, use_secondaries=True):
    """The same nearest-first walk as route_open, but snapshotting the pool as it passes each budget.
    Opening is monotone -- a larger budget opens the same clusters in the same order and then more --
    so one walk answers every budget, and the arms are compared at exactly equal scan work."""
    entry_centroids, entry_children = context
    ordered_budgets = sorted(budgets)
    pools = {}
    if entry_centroids.shape[0] == 0:
        return {budget: set() for budget in ordered_budgets}
    entry_distance = hamming_weight(torch.bitwise_xor(query_vector, entry_centroids))
    chosen = torch.topk(entry_distance, min(open_supers, entry_centroids.shape[0]), largest=False).indices.tolist()
    candidate_clusters = []
    for entry in chosen:
        candidate_clusters.extend(entry_children[entry])
    candidates = torch.tensor(candidate_clusters, dtype=torch.int64, device=device)
    cluster_distance = hamming_weight(torch.bitwise_xor(query_vector, manager.packed_base_centroid_matrix[candidates]))
    opened, pending = set(), list(ordered_budgets)
    for cluster_id in candidates[torch.argsort(cluster_distance)].tolist():
        cluster = manager.base_cluster_list[cluster_id]
        opened.update(cluster.doc_ids_list)
        if use_secondaries:
            opened.update(cluster.secondary_doc_ids_list)
        while pending and len(opened) >= pending[0]:
            pools[pending.pop(0)] = set(opened)
        if not pending:
            break
    for budget in pending:                 # the structure ran out of documents before this budget
        pools[budget] = set(opened)
    return pools


def route_open(manager, context, query_vector, open_supers, budget, use_secondaries=True):
    """Documents scanned for one query: open the K nearest entries, rank their base clusters by centroid
    Hamming, then open nearest-first, pooling deduplicated primary (+ secondary) documents until the budget."""
    entry_centroids, entry_children = context
    number_of_entries = entry_centroids.shape[0]
    if number_of_entries == 0:
        return set()
    entry_distance = hamming_weight(torch.bitwise_xor(query_vector, entry_centroids))
    chosen = torch.topk(entry_distance, min(open_supers, number_of_entries), largest=False).indices.tolist()
    candidate_clusters = []
    for entry in chosen:
        candidate_clusters.extend(entry_children[entry])
    candidates = torch.tensor(candidate_clusters, dtype=torch.int64, device=device)
    cluster_distance = hamming_weight(torch.bitwise_xor(query_vector, manager.packed_base_centroid_matrix[candidates]))
    opened = set()
    for cluster_id in candidates[torch.argsort(cluster_distance)].tolist():
        cluster = manager.base_cluster_list[cluster_id]
        opened.update(cluster.doc_ids_list)
        if use_secondaries:
            opened.update(cluster.secondary_doc_ids_list)
        if len(opened) >= budget:
            break
    return opened


# ---------------------------------------------------------------- metrics
def measure_structure(manager):
    base_ids = active_base_ids(manager)
    sizes = sorted((len(manager.base_cluster_list[b].doc_ids_list) for b in base_ids), reverse=True)
    documents_in_clusters = sum(sizes)
    return {"base_clusters": len(base_ids), "superclusters": len(manager.top_down_map),
            "super_less": len(manager.super_less_base_cluster), "largest_cluster": sizes[0] if sizes else 0,
            "median_cluster": sizes[len(sizes) // 2] if sizes else 0,
            "documents": int(manager.global_doc_count),
            "conserved": documents_in_clusters == int(manager.global_doc_count)}


def measure_self_miss(manager, context, open_supers, budget, use_secondaries=True):
    """Route each sampled document by its own vector; a miss means it was not in the scanned set."""
    document_to_cluster = {}
    for b in active_base_ids(manager):
        for document_id in manager.base_cluster_list[b].doc_ids_list:
            document_to_cluster[document_id] = b
    sample = random.Random(SELF_MISS_SEED).sample(list(document_to_cluster.keys()),
                                                  min(SELF_MISS_SAMPLE, len(document_to_cluster)))
    misses = scanned = 0
    for document_id in sample:
        opened = route_open(manager, context, manager.global_packed_doc_matrix[document_id],
                            open_supers, budget, use_secondaries)
        scanned += len(opened)
        misses += document_id not in opened
    return misses / max(len(sample), 1), scanned / max(len(sample), 1)


def score_run(run, qrels):
    import pytrec_eval
    evaluation = pytrec_eval.RelevanceEvaluator(qrels, NDCG_METRICS).evaluate(run)
    count = max(len(evaluation), 1)
    return (sum(r["ndcg_cut_10"] for r in evaluation.values()) / count,
            sum(r["recall_100"] for r in evaluation.values()) / count,
            sum(r["recip_rank"] for r in evaluation.values()) / count)


def measure_quality(manager, context, query_vectors, query_ids, qrels, pos_to_docid,
                    open_supers, budget, use_secondaries=True):
    """nDCG@10 / Recall@100 / MRR@10 of the proposed route, against the exhaustive binary ceiling."""
    documents = manager.global_packed_doc_matrix[:int(manager.global_doc_count)]
    run, scanned = {}, 0
    for query_index, query_id in enumerate(query_ids):
        opened = route_open(manager, context, query_vectors[query_index], open_supers, budget, use_secondaries)
        scanned += len(opened)
        opened_tensor = torch.tensor(list(opened), dtype=torch.int64, device=device)
        distance = hamming_weight(torch.bitwise_xor(query_vectors[query_index], manager.global_packed_doc_matrix[opened_tensor]))
        sorted_distance, sorted_index = torch.sort(distance)
        run[query_id] = {pos_to_docid[p]: float(-d) for p, d in
                         zip(opened_tensor[sorted_index][:100].tolist(), sorted_distance[:100].tolist())}
    ndcg, recall, mrr = score_run(run, qrels)

    ceiling_run = {}
    for query_index, query_id in enumerate(query_ids):
        distance = hamming_weight(torch.bitwise_xor(query_vectors[query_index], documents))
        order = torch.argsort(distance)[:100]
        ceiling_run[query_id] = {pos_to_docid[p.item()]: float(-distance[p].item()) for p in order}
    ceiling_ndcg, ceiling_recall, ceiling_mrr = score_run(ceiling_run, qrels)
    return {"ndcg": ndcg, "recall": recall, "mrr": mrr,
            "ceiling_ndcg": ceiling_ndcg, "ceiling_recall": ceiling_recall, "ceiling_mrr": ceiling_mrr,
            "percent_of_ceiling": ndcg / ceiling_ndcg if ceiling_ndcg else 0.0,
            "scanned_per_query": scanned / max(len(query_ids), 1)}


def true_neighbours(manager, sample_ids, neighbours=10, block=None):
    """Brute-force top-`neighbours` Hamming neighbours of each sampled document over the whole corpus --
    the ground truth for "which documents should have been grouped together"."""
    documents = manager.global_packed_doc_matrix[:int(manager.global_doc_count)]
    if block is None:                    # each probe costs N * PACKED_DIM * 8 bytes; hold it near 512 MB
        block = max(1, int(512e6 / max(documents.shape[0] * documents.shape[1] * 8, 1)))
    print(f"  true {neighbours}-NN for {len(sample_ids)} probes over {documents.shape[0]} documents "
          f"(block {block}) ...", flush=True)
    truth = {}
    for start in range(0, len(sample_ids), block):
        block_ids = sample_ids[start:start + block]
        probes = manager.global_packed_doc_matrix[torch.tensor(block_ids, dtype=torch.int64, device=device)]
        distance = hamming_weight(torch.bitwise_xor(probes.unsqueeze(1), documents.unsqueeze(0)))
        nearest = torch.topk(distance, neighbours + 1, largest=False).indices      # +1: the probe itself
        for row, document_id in enumerate(block_ids):
            truth[document_id] = {d for d in nearest[row].tolist() if d != document_id}
    return truth


def measure_budget_sweep(manager, context, open_supers, budgets, query_vectors=None, query_ids=None,
                         qrels=None, pos_to_docid=None, use_secondaries=True, neighbour_sample=2000):
    """Three curves over the scan budget, all at equal scan work between arms:

      nDCG / Recall / MRR   -- does better grouping show up in retrieval when the budget is tight?
      true-10-NN recall     -- query-free: of the 10 documents that SHOULD have been co-located with a
                               document, how many does routing by that document's own vector reach?
      self-miss             -- does a document's own vector even reach the document itself?

    A well-grouped structure reaches its quality early and flattens; a poorly grouped one keeps climbing
    because the relevant documents are spread over clusters the walk opens late."""
    document_ids = [document_id for b in active_base_ids(manager)
                    for document_id in manager.base_cluster_list[b].doc_ids_list]
    sampler = random.Random(SELF_MISS_SEED)
    self_miss_sample = sampler.sample(document_ids, min(SELF_MISS_SAMPLE, len(document_ids)))
    neighbour_ids = sampler.sample(document_ids, min(neighbour_sample, len(document_ids)))
    truth = true_neighbours(manager, neighbour_ids)

    curves = {budget: {"self_miss": 0, "neighbour_hits": 0, "neighbour_total": 0,
                       "scanned": 0, "run": {}} for budget in budgets}
    for document_id in self_miss_sample:
        pools = route_open_budgets(manager, context, manager.global_packed_doc_matrix[document_id],
                                   open_supers, budgets, use_secondaries)
        for budget, pool in pools.items():
            curves[budget]["self_miss"] += document_id not in pool
            curves[budget]["scanned"] += len(pool)
    for document_id in neighbour_ids:
        pools = route_open_budgets(manager, context, manager.global_packed_doc_matrix[document_id],
                                   open_supers, budgets, use_secondaries)
        for budget, pool in pools.items():
            curves[budget]["neighbour_hits"] += len(truth[document_id] & pool)
            curves[budget]["neighbour_total"] += len(truth[document_id])
    print(f"  sweeping budgets {sorted(budgets)} over {len(self_miss_sample)} self probes, "
          f"{len(neighbour_ids)} neighbour probes, {len(query_ids or [])} queries ...", flush=True)
    if query_ids:
        for query_index, query_id in enumerate(query_ids):
            pools = route_open_budgets(manager, context, query_vectors[query_index],
                                       open_supers, budgets, use_secondaries)
            for budget, pool in pools.items():
                pool_tensor = torch.tensor(list(pool), dtype=torch.int64, device=device)
                distance = hamming_weight(torch.bitwise_xor(query_vectors[query_index],
                                                            manager.global_packed_doc_matrix[pool_tensor]))
                sorted_distance, sorted_index = torch.sort(distance)
                curves[budget]["run"][query_id] = {
                    pos_to_docid[p]: float(-d) for p, d in
                    zip(pool_tensor[sorted_index][:100].tolist(), sorted_distance[:100].tolist())}

    rows = []
    for budget in sorted(budgets):
        curve = curves[budget]
        row = {"budget": budget, "scanned": curve["scanned"] / max(len(self_miss_sample), 1),
               "self_miss": curve["self_miss"] / max(len(self_miss_sample), 1),
               "neighbour_recall": curve["neighbour_hits"] / max(curve["neighbour_total"], 1)}
        if curve["run"]:
            row["ndcg"], row["recall"], row["mrr"] = score_run(curve["run"], qrels)
        rows.append(row)
    return rows


def print_budget_sweep(rows):
    has_quality = "ndcg" in rows[0]
    header = f"  {'budget':>7} | {'scanned':>8} | {'self-miss':>9} | {'10-NN recall':>12}"
    print("\n  quality and reachability against scan budget (equal scan work in both arms)")
    print(header + (f" | {'nDCG@10':>8} | {'Recall@100':>10} | {'MRR@10':>8}" if has_quality else ""))
    for row in rows:
        line = (f"  {row['budget']:>7} | {row['scanned']:>8.0f} | {row['self_miss']:>8.1%} | "
                f"{row['neighbour_recall']:>11.1%}")
        if has_quality:
            line += f" | {row['ndcg']:>8.3f} | {row['recall']:>10.3f} | {row['mrr']:>8.3f}"
        print(line)


def report(name, arm, seed, structure, reachability, quality, cost, extra=None):
    """Print one compact block and write bench_tmp/ablation_<name>_<arm>_s<seed>.json."""
    import os
    self_miss, scanned_self = reachability
    print("\n" + "=" * 78)
    print(f"  ABLATION {name} | arm = {arm} | seed = {seed} | N = {structure['documents']}")
    print("=" * 78)
    print(f"  structure    | base {structure['base_clusters']} · supers {structure['superclusters']} · "
          f"super-less {structure['super_less']} · largest {structure['largest_cluster']} · "
          f"median {structure['median_cluster']} · conserved {structure['conserved']}")
    print(f"  reachability | self-miss {self_miss:.1%} · scanned {scanned_self:.0f} docs")
    if quality:
        print(f"  quality      | nDCG@10 {quality['ndcg']:.3f} · Recall@100 {quality['recall']:.3f} · "
              f"MRR@10 {quality['mrr']:.3f} · {quality['percent_of_ceiling']:.1%} of ceiling "
              f"(ceiling {quality['ceiling_ndcg']:.3f}) · scanned {quality['scanned_per_query']:.0f} docs/query")
    print(f"  build        | {cost['build_seconds']:.1f} s · routing {cost['routing_ms_mean']:.2f} ms/doc "
          f"(first 10% {cost['routing_ms_first10']:.2f} -> last 10% {cost['routing_ms_last10']:.2f}) · "
          f"{cost['maintenance_cycles']} cycles at {cost['maintenance_seconds_mean']:.2f} s")
    if extra:
        for key, value in extra.items():
            if not key.startswith("_"):              # "_" keys are saved to JSON but too bulky to print
                print(f"  {key:<12} | {value}")
    print("=" * 78)
    os.makedirs("bench_tmp", exist_ok=True)
    path = f"bench_tmp/ablation_{name}_{arm}_s{seed}.json"
    json.dump({"ablation": name, "arm": arm, "seed": seed, "structure": structure,
               "self_miss": self_miss, "self_miss_scanned": scanned_self,
               "quality": quality, "cost": cost, "extra": extra},
              open(path, "w"), indent=1, default=str)
    print(f"saved -> {path}")
