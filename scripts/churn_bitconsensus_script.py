"""
CHURN (Chapter 4.4): concurrent insert + delete stress test of BitConsensus with the FINAL PROPOSED
DESIGN at its operating point, running exactly as production would. We only observe and measure.

It asks the mirror of HNSW's deletion weakness (`replace_deleted` ossifies via "unreachable points",
arXiv:2407.07871): under a sustained insert-AND-delete stream, does the engine's own online
reorganization keep the index healthy, or does it ossify? Answered by comparing the CHURNED index with a
FRESH REBUILD on the exact set of surviving docs. Churned == rebuild  =>  no ossification.

ENGINE PATHS (no shortcuts, nothing extra):
  insert : free-slot reuse -> write global matrix -> doc_routing -> doc_insertion += 1; when
           doc_insertion reaches epoch_threshold (src/config.py): maintenance_cycle + secondary_reassignment,
           doc_insertion = 0   (== production live_ingestion line for line; never the deprecated AIMD loop)
  delete : manager.doc_deletion(base_id, vec, doc_id) -> cal_base_centroid(base_id) (src has no delete entry
           point that refreshes the centroid; this mirrors the insert path, which refreshes after bundling)
  Maintenance fires ONLY from that natural cadence. There is NO extra, forced or settle cycle anywhere in the
  default run -- not before probes, not before the final comparison.

RETRIEVAL = the proposed design (Chapter 3.7): K=3 entry points (superclusters + super-less base clusters),
child clusters ranked by centroid Hamming, opened nearest-first pooling deduplicated PRIMARY + SECONDARY docs
until 5000 unique docs. --hard=1 = primary-only ABLATION, never the headline.

CHURN MODEL: build a base index on `--base` docs, then `--rounds` rounds; each round deletes `--churn` live docs
then inserts `--churn` docs (live set ~constant). To isolate churn from drift the corpus is shuffled: every
judged (qrels-relevant) doc is pinned into the base and never deleted (so nDCG reflects STRUCTURE, not coverage);
inserts come from a pool of non-judged docs whose freed corpus positions are recycled on delete.

MEASURED (measurement never changes the run: it has its own random generators and only reads state):
  PER NATURAL CYCLE (default on): right BEFORE the cycle fires and right AFTER it (maintenance_cycle +
      secondary_reassignment): nDCG@10 / Recall@100 / MRR@10, self-miss, #base, #supers, #super-less, orphans,
      largest cluster; plus EVERY ACTION the cycle triggered: MU/MH split queues and splits (+ net base
      clusters), growth-acceleration candidate pairs (+ net), absorption (+ docs orphaned), orphan
      re-routing (+ clusters it spawned), supercluster derives (+ super-less clusters folded in).
  PER ROUND: conservation (docs in clusters == live docs, no duplicates/missing), dead slots, structure,
      self-miss, nDCG -- in the natural state the stream left.
  FINAL: churned vs fresh rebuild (retrieval, exhaustive-ceiling %, query-less structure: neighbor-capture,
      pair co-location, silhouette margin). Under --no-maintenance also churned (+1 maintenance pass).

SAVED (tag = s<seed>[_nomaint][_hard][_<dataset> when not cqa], so runs never overwrite each other):
  bench_tmp/churn_structure_<tag>_base.pt          index before any churn           (tools.manager_checkpoint)
  bench_tmp/churn_structure_<tag>_churned.pt       index as the churn left it
  bench_tmp/churn_structure_<tag>_churned_repaired.pt   --no-maintenance only: after the one repair pass
  bench_tmp/churn_structure_<tag>_fresh.pt         fresh rebuild on the surviving docs
  bench_tmp/churn_structure_<tag>_idmap.json       doc slot -> corpus doc id for base / churned / fresh
  bench_tmp/churn_analysis_<tag>.json              every number above (per-cycle log included)
  churn_curve_data_<tag>.json                      Figure 4.3 input for scripts/plot_churn_curve.py
  Reload a structure:  from tools.manager_checkpoint import load_manager; m = load_manager(path)

Flags: --hard=1 primary-only ablation · --no-maintenance=1 (no reorganization during churn + one repair pass at
the end = the maintenance on/off ablation) · --no-per-round-ndcg=1 · --no-cycle-probe=1 (skip before/after-cycle
measurement) · --qsample=N (cap judged queries) · --sample=N (self-miss sample) · --seed=S

Run:
  python -m scripts.churn_bitconsensus_script \
     --data=cqa:dataset/cqadupstack/android,dataset/cqadupstack/english,dataset/cqadupstack/gaming \
     --n=100000 --base=40000 --rounds=40 --churn=10000
  # quick local smoke (no qrels)
  python -m scripts.churn_bitconsensus_script --data=agnews --n=6000 --base=3000 --rounds=3 --churn=1500
"""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
import sys
import json
import time
import random
from collections import deque
import torch

from src.config import D, device, epoch_threshold
from src.utils.bitops import hamming_weight
from src.manager import Manager
from src.utils.warm_up_func import warm_up_pipeline
from src.utils.maintenance_func import maintenance_cycle, secondary_reassignment
from src.utils.live_ingestion import doc_routing
import src.utils.maintenance_func as maintenance_module
import src.utils.live_ingestion as live_ingestion_module
from tools.manager_checkpoint import save_manager
from scripts.provenance import check_design_provenance, assert_int16_accumulator

provenance = check_design_provenance()


def get_arg(flag, default=None):
    return next((a.split("=", 1)[1] for a in sys.argv if a.startswith(flag + "=")), default)


data_spec = get_arg("--data", "agnews")
target_n = int(get_arg("--n", "6000"))
base_n_arg = get_arg("--base", None)
rounds = int(get_arg("--rounds", "6"))
churn_k = int(get_arg("--churn", "500"))
budget_docs = int(get_arg("--budget", "5000"))
open_supers = int(get_arg("--open-supers", "3"))
use_secondaries = int(get_arg("--hard", "0")) == 0     # SOFT = the proposed design; --hard=1 = ablation only
sample_size = int(get_arg("--sample", "2000"))
seed = int(get_arg("--seed", "0"))
shuffle_on = int(get_arg("--shuffle", "1"))
no_maintenance = int(get_arg("--no-maintenance", "0"))
no_round_ndcg = int(get_arg("--no-per-round-ndcg", "0"))
cycle_probe_on = int(get_arg("--no-cycle-probe", "0")) == 0

churn_rng = random.Random(seed)                          # drives the CHURN (which docs, base order) only
measurement_rng = random.Random(seed + 1_000_003)        # measurement sampling -- never touches the churn
torch.manual_seed(seed)                                  # pins the engine's only unseeded source (db-FPA)

dataset_name = "" if data_spec.startswith("cqa:") else "_" + data_spec.rstrip("/").split("/")[-1]
run_tag = f"s{seed}" + ("_nomaint" if no_maintenance else "") + ("" if use_secondaries else "_hard") + dataset_name
os.makedirs("bench_tmp", exist_ok=True)
print(f"operating point: open-supers={open_supers} budget={budget_docs} "
      f"routing={'SOFT (primary+secondary)' if use_secondaries else 'HARD (primary-only) ABLATION'} | "
      f"maintenance={'OFF during churn (ablation)' if no_maintenance else 'natural flat interval'} | seed={seed} | tag={run_tag}\n")


# ==================================================================================================
# Maintenance-action observation (RUNTIME wrappers around src functions; they only read state before and
# after calling the real function and return its result unchanged. src/ is NOT modified.)
# ==================================================================================================
maintenance_counts = {}
maintenance_log = []
current_phase = ["init"]

ACTION_KEYS = ("MU_queued", "MU_split", "MU_split_net_base",
               "MH_overgrown_queued", "MH_split", "MH_split_success", "MH_split_net_base",
               "GA_candidate_pairs", "growth_acceleration_net_base",
               "absorption_net_base", "docs_orphaned_by_absorption",
               "orphans_rerouted", "orphan_reassignment_net_base",
               "derive_supercluster", "super_less_folded")


def add_count(key, value):
    maintenance_counts[key] = maintenance_counts.get(key, 0) + value


def count_base_clusters(manager):
    return sum(1 for cluster_id in range(manager.max_base_cluster_idx) if manager.base_cluster_list[cluster_id] is not None)


def observe(name, function):
    def observed(manager, *arguments, **keyword_arguments):
        base_before = count_base_clusters(manager)
        orphans_before = len(manager.orphan_doc)
        super_less_before = len(manager.super_less_base_cluster)
        if name == "growth_acceleration" and arguments:
            add_count("GA_candidate_pairs", int(arguments[0].numel()))
        if name == "orphan_reassignment":
            add_count("orphans_rerouted", orphans_before)
        if name == "derive_supercluster":
            add_count("derive_supercluster", 1)
            add_count("super_less_folded", super_less_before)
        result = function(manager, *arguments, **keyword_arguments)
        net_base = count_base_clusters(manager) - base_before
        if name == "triage_dirty_mature_queue":
            add_count("MU_queued", int(result[0].numel())); add_count("MH_overgrown_queued", int(result[1].numel()))
        elif name == "MU_split":
            add_count("MU_split", 1); add_count("MU_split_net_base", net_base)
        elif name == "MH_split":
            add_count("MH_split", 1); add_count("MH_split_net_base", net_base)
            if result is not None:
                add_count("MH_split_success", 1)
        elif name == "growth_acceleration":
            add_count("growth_acceleration_net_base", net_base)
        elif name == "absorption":
            add_count("absorption_net_base", net_base)
            add_count("docs_orphaned_by_absorption", len(manager.orphan_doc) - orphans_before)
        elif name == "orphan_reassignment":
            add_count("orphan_reassignment_net_base", net_base)
        return result
    return observed


for function_name in ("triage_dirty_mature_queue", "MU_split", "MH_split", "growth_acceleration",
                      "absorption", "derive_supercluster"):
    setattr(maintenance_module, function_name, observe(function_name, getattr(maintenance_module, function_name)))
# maintenance_cycle imports orphan_reassignment from live_ingestion at call time -> the observed version is used
live_ingestion_module.orphan_reassignment = observe("orphan_reassignment", live_ingestion_module.orphan_reassignment)


def structure_snapshot(manager):
    sizes = [len(manager.base_cluster_list[c].doc_ids_list)
             for c in range(manager.max_base_cluster_idx) if manager.base_cluster_list[c] is not None]
    return {"base": len(sizes), "supers": len(manager.top_down_map), "largest": max(sizes) if sizes else 0,
            "super_less": len(manager.super_less_base_cluster), "orphans": len(manager.orphan_doc)}


def observed_maintenance_cycle(manager, phase=None):
    """The production maintenance_cycle, with the actions it triggered recorded (counter deltas)."""
    counts_before = {key: maintenance_counts.get(key, 0) for key in ACTION_KEYS}
    structure_before = structure_snapshot(manager)
    rho = maintenance_cycle(manager)
    entry = {"phase": phase or current_phase[0], "rho": round(float(rho), 4),
             "structure_before": structure_before, "structure_after_maintenance": structure_snapshot(manager),
             "actions": {key: maintenance_counts.get(key, 0) - counts_before[key] for key in ACTION_KEYS}}
    maintenance_log.append(entry)
    return entry


NDCG_METRICS = {"ndcg_cut_10", "recall_100", "recip_rank"}


# ------------------------------------------------------------------ data
def load_corpus_and_queries(spec, n):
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
        raise SystemExit(f"unknown --data={spec}")
    packed_corpus = torch.cat([torch.load(f"{d}/packed_corpus.pt", weights_only=True) for d in dirs])[:n]
    pos_to_docid, query_ids, qrels, packed_query_parts = [], [], {}, []
    for d in dirs:
        name = d.rstrip("/").split("/")[-1]
        ids = json.load(open(f"{d}/sample_ids.json"))
        corpus_ids, qids = ids["corpus_ids"], ids["query_ids"]
        packed_queries = torch.load(f"{d}/packed_queries.pt", weights_only=True)
        _, _, _, _, qrels_raw = load_beir(d)
        pos_to_docid.extend(f"{name}:{cid}" for cid in corpus_ids)
        query_row = {q: i for i, q in enumerate(qids)}
        for q in qids:
            if q in qrels_raw:
                global_query_id = f"{name}:{q}"
                query_ids.append(global_query_id)
                packed_query_parts.append(packed_queries[query_row[q]].unsqueeze(0))
                qrels[global_query_id] = {f"{name}:{doc}": score for doc, score in qrels_raw[q].items()}
    pos_to_docid = pos_to_docid[:packed_corpus.shape[0]]
    return packed_corpus, torch.cat(packed_query_parts), query_ids, qrels, pos_to_docid


packed_corpus, query_packed, query_ids, qrels, pos_to_docid = load_corpus_and_queries(data_spec, target_n)
query_cap = int(get_arg("--qsample", "0"))
if query_cap and query_ids and len(query_ids) > query_cap:
    kept_queries = sorted(random.Random(7).sample(range(len(query_ids)), query_cap))
    query_ids = [query_ids[i] for i in kept_queries]
    query_packed = query_packed[torch.tensor(kept_queries, dtype=torch.int64)]
    qrels = {q: qrels[q] for q in query_ids}
    print(f"(sampled {query_cap} of the judged queries for nDCG)")
query_on_device = query_packed.to(device) if query_packed is not None else None
packed_on_device = packed_corpus.to(device)
corpus_len = packed_on_device.shape[0]
base_n = int(base_n_arg) if base_n_arg else min(40000, corpus_len // 2)
do_ndcg = bool(qrels)
print(f"data={data_spec} | corpus {corpus_len} | base {base_n} | {rounds} rounds x {churn_k} churn (insert+delete) | "
      f"judged queries {len(query_ids) if query_ids else 0} | device {device}")
print(f"  target turnover ~{rounds*churn_k/max(base_n,1):.1f}x; non-judged docs are recycled, so the stream does not run out.")


# ------------------------------------------------------------------ engine drivers (production paths)
def ingest_document(manager, vector):
    """Production live_ingestion up to the maintenance check: slot, routing, counter. Returns the doc id."""
    if manager.free_doc_idx:
        doc_id = manager.free_doc_idx.pop()                 # reuse a deleted doc's slot
        manager.global_packed_doc_matrix[doc_id] = vector
    else:
        manager.resize_buffer()
        doc_id = int(manager.global_doc_count)
        manager.global_packed_doc_matrix[doc_id] = vector
        manager.global_doc_count += 1
    doc_routing(manager, vector, doc_id)
    manager.doc_insertion += 1
    return doc_id


def maintenance_due(manager):
    return manager.doc_insertion >= epoch_threshold          # FLAT production interval (never grows)


def run_natural_cycle(manager):
    """Production live_ingestion's cycle: maintenance_cycle + secondary_reassignment, counter reset.
    Under --no-maintenance the reorganization is suppressed during churn (counter still resets)."""
    entry = None
    if not (no_maintenance and current_phase[0] == "churn"):
        entry = observed_maintenance_cycle(manager)
        secondary_reassignment(manager)
    manager.doc_insertion = 0
    return entry


def insert(manager, vector):
    doc_id = ingest_document(manager, vector)
    if maintenance_due(manager):
        run_natural_cycle(manager)
    return doc_id


def build_index(vectors, n):
    """Production build on the first n rows: warm-up (40%) -> maintenance_cycle -> flat-interval stream."""
    manager = Manager()
    warm_count = int(0.4 * n)
    warm_up_pipeline(manager, vectors[:warm_count])
    observed_maintenance_cycle(manager)
    for vector in vectors[warm_count:n]:
        insert(manager, vector)
    return manager                                           # NATURAL end state: no extra/forced settle


def active_base_ids(manager):
    return [b for b in range(manager.max_base_cluster_idx)
            if manager.base_cluster_list[b] is not None and int(manager.base_doc_count_tensor[b]) > 0]


# ------------------------------------------------------------------ the proposed retrieval route
def route_context(manager):
    super_ids = list(manager.top_down_map.keys())
    super_less_ids = list(manager.super_less_base_cluster)
    width, dtype = manager.global_packed_doc_matrix.shape[1], manager.global_packed_doc_matrix.dtype
    super_centroids = (manager.packed_sup_centroid_matrix[torch.tensor(super_ids, dtype=torch.int64, device=device)]
                       if super_ids else torch.empty((0, width), dtype=dtype, device=device))
    super_less_centroids = (manager.packed_base_centroid_matrix[torch.tensor(super_less_ids, dtype=torch.int64, device=device)]
                            if super_less_ids else torch.empty((0, width), dtype=dtype, device=device))
    entry_children = [manager.top_down_map[s] for s in super_ids] + [[b] for b in super_less_ids]
    return torch.cat([super_centroids, super_less_centroids]), entry_children


def route_open(manager, context, query_vector, k, budget):
    """Doc slots scanned for one query (SOFT unless --hard=1), budget in UNIQUE docs."""
    entry_centroids, entry_children = context
    number_of_entries = entry_centroids.shape[0]
    if number_of_entries == 0:
        return []
    entry_distance = hamming_weight(torch.bitwise_xor(query_vector, entry_centroids))
    chosen = torch.topk(entry_distance, min(k, number_of_entries), largest=False).indices.tolist()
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
    return list(opened)


# ------------------------------------------------------------------ measurement (read-only)
def measure_structure(manager, live_ids):
    base_ids = active_base_ids(manager)
    sizes = sorted((len(manager.base_cluster_list[b].doc_ids_list) for b in base_ids), reverse=True)
    in_cluster, duplicates = {}, 0
    for b in base_ids:
        for doc_id in manager.base_cluster_list[b].doc_ids_list:
            if doc_id in in_cluster:
                duplicates += 1
            in_cluster[doc_id] = b
    missing = len(set(live_ids) - set(in_cluster.keys()) - set(manager.orphan_doc))
    return dict(base=len(base_ids), giant=sizes[0] if sizes else 0, supers=len(manager.top_down_map),
                super_less=len(manager.super_less_base_cluster), docs_in=len(in_cluster), dup=duplicates,
                orphans=len(manager.orphan_doc), missing=missing, slots=int(manager.global_doc_count), live=len(live_ids))


def measure_self_miss(manager, context, live_ids):
    sample = measurement_rng.sample(list(live_ids), min(sample_size, len(live_ids)))
    misses = sum(1 for doc_id in sample
                 if doc_id not in set(route_open(manager, context, manager.global_packed_doc_matrix[doc_id], open_supers, budget_docs)))
    return misses / max(len(sample), 1)


def score_run(run):
    import pytrec_eval
    evaluation = pytrec_eval.RelevanceEvaluator(qrels, NDCG_METRICS).evaluate(run)
    count = max(len(evaluation), 1)
    return (sum(r["ndcg_cut_10"] for r in evaluation.values()) / count,
            sum(r["recall_100"] for r in evaluation.values()) / count,
            sum(r["recip_rank"] for r in evaluation.values()) / count)


def measure_ndcg(manager, context, id_to_docid, ceiling_live=None):
    """(nDCG@10, Recall@100, MRR@10[, % of exhaustive ceiling]) of the proposed route vs qrels."""
    run = {}
    for query_index, query_id in enumerate(query_ids):
        opened = route_open(manager, context, query_on_device[query_index], open_supers, budget_docs)
        if not opened:
            continue
        opened_tensor = torch.tensor(opened, dtype=torch.int64, device=device)
        distance = hamming_weight(torch.bitwise_xor(query_on_device[query_index], manager.global_packed_doc_matrix[opened_tensor]))
        sorted_distance, sorted_index = torch.sort(distance)
        run[query_id] = {id_to_docid[p]: float(-d) for p, d in
                         zip(opened_tensor[sorted_index][:100].tolist(), sorted_distance[:100].tolist()) if p in id_to_docid}
    ndcg, recall, mrr = score_run(run)
    if ceiling_live is None:
        return ndcg, recall, mrr
    live_tensor = torch.tensor(ceiling_live, dtype=torch.int64, device=device)
    live_vectors = manager.global_packed_doc_matrix[live_tensor]
    ceiling_run = {}
    for query_index, query_id in enumerate(query_ids):
        distance = hamming_weight(torch.bitwise_xor(query_on_device[query_index], live_vectors))
        order = torch.argsort(distance)[:100]
        ceiling_run[query_id] = {id_to_docid[int(live_tensor[p])]: float(-distance[p].item()) for p in order
                                 if int(live_tensor[p]) in id_to_docid}
    ceiling_ndcg, _, _ = score_run(ceiling_run)
    return ndcg, recall, mrr, (ndcg / ceiling_ndcg if ceiling_ndcg else 0.0)


def structural_metrics(manager, live_ids, id_to_docid, qrels_map, sample=2000, knn_k=10):
    """Query-less structure on the live docs: neighbor-capture@k (+lift), pair co-location (+lift), silhouette margin."""
    live = list(live_ids)
    live_count = len(live)
    if live_count == 0:
        return {}
    measurement_generator = torch.Generator().manual_seed(seed)      # never touches the global torch RNG
    live_position = {doc_id: i for i, doc_id in enumerate(live)}
    doc_to_cluster = torch.full((int(manager.global_doc_count),), -1, dtype=torch.int64, device=device)
    active, sizes = [], []
    for c in range(manager.max_base_cluster_idx):
        cluster = manager.base_cluster_list[c]
        if cluster is not None and len(cluster.doc_ids_list) > 0:
            active.append(c); sizes.append(len(cluster.doc_ids_list))
            for doc_id in cluster.doc_ids_list:
                doc_to_cluster[doc_id] = c
    total = sum(sizes)
    expected = sum(s * (s - 1) for s in sizes) / max(total * (total - 1), 1)
    docs = manager.global_packed_doc_matrix
    live_tensor = torch.tensor(live, dtype=torch.int64, device=device)
    live_docs = docs[live_tensor]

    sampled = live_tensor[torch.randperm(live_count, generator=measurement_generator)[:min(sample, live_count)].to(device)]
    capture_hits = capture_total = 0
    for s in range(0, len(sampled), 256):
        idx = sampled[s:s + 256]
        distance_matrix = hamming_weight(torch.bitwise_xor(docs[idx].unsqueeze(1), live_docs.unsqueeze(0)))
        for row, doc_id in enumerate(idx.tolist()):
            distance_matrix[row, live_position[doc_id]] = D + 1
        neighbours = live_tensor[torch.topk(distance_matrix, knn_k, largest=False).indices]
        own = doc_to_cluster[idx].unsqueeze(1)
        hit = (doc_to_cluster[neighbours] == own) & (own >= 0)
        capture_hits += int(hit.sum()); capture_total += hit.numel()
    capture = capture_hits / max(capture_total, 1)
    out = {"capture": capture, "capture_lift": capture / max(expected, 1e-9)}

    if qrels_map:
        docid_to_slot = {v: k for k, v in id_to_docid.items()}
        same = pairs = 0
        for _q, rels in qrels_map.items():
            slots = [docid_to_slot[d] for d, score in rels.items() if score > 0 and d in docid_to_slot]
            for i in range(len(slots)):
                for j in range(i + 1, len(slots)):
                    pairs += 1
                    if int(doc_to_cluster[slots[i]]) == int(doc_to_cluster[slots[j]]) >= 0:
                        same += 1
        if pairs:
            out["coloc"] = same / pairs; out["coloc_lift"] = (same / pairs) / max(expected, 1e-9)

    centroids = manager.packed_base_centroid_matrix[torch.tensor(active, dtype=torch.int64, device=device)]
    local_of = {c: i for i, c in enumerate(active)}
    sampled = live_tensor[torch.randperm(live_count, generator=measurement_generator)[:min(sample, live_count)].to(device)]
    margins = []
    for s in range(0, len(sampled), 256):
        idx = sampled[s:s + 256]
        distance_matrix = hamming_weight(torch.bitwise_xor(docs[idx].unsqueeze(1), centroids.unsqueeze(0))).float()
        own_local = torch.tensor([local_of.get(int(doc_to_cluster[i]), 0) for i in idx.tolist()], device=device)
        own_distance = distance_matrix.gather(1, own_local.unsqueeze(1)).squeeze(1)
        distance_matrix.scatter_(1, own_local.unsqueeze(1), float(D + 1))
        margins.append(((distance_matrix.min(dim=1).values - own_distance) / D).cpu())
    margin = torch.cat(margins)
    out["sil_margin"] = float(margin.mean()); out["sil_pct_right"] = float((margin > 0).float().mean())
    return out


def quick_probe(manager, id_to_docid, live_ids, with_ndcg):
    context = route_context(manager)
    structure = measure_structure(manager, live_ids)
    result = {"base": structure["base"], "supers": structure["supers"], "super_less": structure["super_less"],
              "orphans": structure["orphans"], "giant": structure["giant"],
              "self_miss": measure_self_miss(manager, context, live_ids), "ndcg": None, "recall": None, "mrr": None}
    if with_ndcg:
        result["ndcg"], result["recall"], result["mrr"] = measure_ndcg(manager, context, id_to_docid)
    return result, structure


HEADER = (f"{'checkpoint':>16} | {'live':>6} {'slots':>6} {'dead':>5} | {'base':>4} {'giant':>5} {'sup':>3} {'s-less':>6} | "
          f"{'cons':>5} {'dup':>3} {'miss':>4} | {'self-miss':>9}")


def probe(manager, id_to_docid, live_ids, label, with_ndcg):
    result, structure = quick_probe(manager, id_to_docid, live_ids, with_ndcg)
    dead = structure["slots"] - structure["live"]
    conserved = (structure["docs_in"] + structure["orphans"] == structure["live"]
                 and structure["dup"] == 0 and structure["missing"] == 0)
    print(f"{label:>16} | {structure['live']:>6} {structure['slots']:>6} {dead:>5} | {structure['base']:>4} "
          f"{structure['giant']:>5} {structure['supers']:>3} {structure['super_less']:>6} | {'OK' if conserved else 'BAD':>5} "
          f"{structure['dup']:>3} {structure['missing']:>4} | {result['self_miss']:>8.1%}")
    if with_ndcg:
        print(f"{'':>16}   -> nDCG@10 {result['ndcg']:.3f}  Recall@100 {result['recall']:.3f}  MRR@10 {result['mrr']:.3f}")
    result.update(conserved=conserved, dead=dead)
    return result


def describe_actions(actions):
    return (f"MU queued {actions['MU_queued']} split {actions['MU_split']} (net {actions['MU_split_net_base']:+d}) · "
            f"MH overgrown {actions['MH_overgrown_queued']} split {actions['MH_split_success']}/{actions['MH_split']} "
            f"(net {actions['MH_split_net_base']:+d}) · GA pairs {actions['GA_candidate_pairs']} "
            f"(net {actions['growth_acceleration_net_base']:+d}) · absorption net {actions['absorption_net_base']:+d}, "
            f"orphaned {actions['docs_orphaned_by_absorption']} docs · re-routed {actions['orphans_rerouted']} "
            f"(net {actions['orphan_reassignment_net_base']:+d}) · derive x{actions['derive_supercluster']}, "
            f"folded {actions['super_less_folded']} super-less")


def save_structure(manager, state, note):
    path = f"bench_tmp/churn_structure_{run_tag}_{state}.pt"
    save_manager(manager, path, note=f"churn {state} | {note} | commit {provenance['commit']} | seed {seed}")
    print(f"saved structure -> {path}")


# ------------------------------------------------------------------ run
protected = set()
if do_ndcg:
    for _q, rels in qrels.items():
        protected.update(d for d, score in rels.items() if score > 0)     # never delete a judged-relevant doc

print("\nbuilding base index ...")
start_time = time.perf_counter()
protected_positions = [i for i in range(corpus_len) if (pos_to_docid[i] if pos_to_docid else i) in protected]
unprotected_positions = [i for i in range(corpus_len) if (pos_to_docid[i] if pos_to_docid else i) not in protected]
if shuffle_on:
    churn_rng.shuffle(unprotected_positions)
fill = max(0, base_n - len(protected_positions))
base_order = protected_positions + unprotected_positions[:fill]
if shuffle_on:
    churn_rng.shuffle(base_order)                    # so warm-up isn't all-judged
base_n_effective = len(base_order)
insert_pool = deque(unprotected_positions[fill:])    # non-judged docs to insert; recycled on delete
current_phase[0] = "build-base"
manager = build_index(packed_on_device[torch.tensor(base_order, dtype=torch.int64, device=device)], base_n_effective)
assert_int16_accumulator(manager)
live_ids = set(range(base_n_effective))
id_to_position = {j: base_order[j] for j in range(base_n_effective)}
id_to_docid = {j: (pos_to_docid[base_order[j]] if pos_to_docid else base_order[j]) for j in range(base_n_effective)}
print(f"base built in {time.perf_counter()-start_time:.0f}s | {len(protected_positions)} judged pinned · "
      f"pool {len(insert_pool)} non-judged · shuffle={shuffle_on}")
save_structure(manager, "base", f"{data_spec} base={base_n_effective}")
id_maps = {"base": {str(k): v for k, v in id_to_docid.items()}}

print("\nlegend: live=live docs · slots=global-matrix rows · dead=allocated-but-unused rows · s-less=super-less clusters "
      "· cons=conservation · self-miss=own-vector reachability\n")
print(HEADER)
base_probe = probe(manager, id_to_docid, live_ids, "base", do_ndcg)

inserted_total = deleted_total = 0
per_round_log = []
cycle_log = []
current_phase[0] = "churn"
for round_number in range(1, rounds + 1):
    doc_to_base = {}
    for b in active_base_ids(manager):
        for doc_id in manager.base_cluster_list[b].doc_ids_list:
            doc_to_base[doc_id] = b
    # deletions (never a judged doc) -- recycle the freed corpus position back into the pool
    candidates = [d for d in live_ids if d in doc_to_base and id_to_docid.get(d) not in protected]
    for doc_id in churn_rng.sample(candidates, min(churn_k, len(candidates))):
        base_id = doc_to_base[doc_id]
        manager.doc_deletion(base_id, manager.global_packed_doc_matrix[doc_id], doc_id)
        if manager.base_cluster_list[base_id] is not None:
            manager.cal_base_centroid(base_id)
        live_ids.discard(doc_id)
        insert_pool.append(id_to_position.pop(doc_id))
        id_to_docid.pop(doc_id, None)
        deleted_total += 1
    # insertions -- production ingestion; when the natural cadence is due, observe before and after the cycle
    for inserted_in_round in range(1, churn_k + 1):
        if not insert_pool:
            break
        position = insert_pool.popleft()
        doc_id = ingest_document(manager, packed_on_device[position])
        id_to_position[doc_id] = position
        id_to_docid[doc_id] = pos_to_docid[position] if pos_to_docid else position
        live_ids.add(doc_id)
        inserted_total += 1
        if not maintenance_due(manager):
            continue
        cycle_runs = not no_maintenance
        before = quick_probe(manager, id_to_docid, live_ids, do_ndcg)[0] if (cycle_runs and cycle_probe_on) else None
        entry = run_natural_cycle(manager)
        if entry is None:
            continue
        entry.update(round=round_number, inserted_in_round=inserted_in_round)
        after = quick_probe(manager, id_to_docid, live_ids, do_ndcg)[0] if cycle_probe_on else None
        entry.update(before=before, after=after)
        cycle_log.append(entry)
        if cycle_probe_on:
            quality = (f"nDCG {before['ndcg']:.3f} -> {after['ndcg']:.3f} ({after['ndcg']-before['ndcg']:+.3f}) · "
                       f"R@100 {before['recall']:.3f} -> {after['recall']:.3f} · " if do_ndcg else "")
            print(f"    cycle {len(cycle_log):>3} (round {round_number}, +{inserted_in_round} docs) | {quality}"
                  f"self-miss {before['self_miss']:.1%} -> {after['self_miss']:.1%} · base {before['base']} -> {after['base']} · "
                  f"supers {before['supers']} -> {after['supers']} · super-less {before['super_less']} -> {after['super_less']}")
            print(f"              actions: {describe_actions(entry['actions'])}")
    round_probe = probe(manager, id_to_docid, live_ids, f"round {round_number}", do_ndcg and not no_round_ndcg)
    round_probe["round"] = round_number
    per_round_log.append(round_probe)

print(f"\ntotal churn: {inserted_total} inserted, {deleted_total} deleted ({deleted_total/max(base_n_effective,1):.1f}x turnover)")

# ------------------------------------------------------------------ churned vs fresh rebuild
print("\n================ CHURNED vs FRESH REBUILD (same surviving docs) — the ossification test ================")
live_sorted = sorted(live_ids)


def snapshot(m, live, id_map, tag):
    context = route_context(m)
    structure = measure_structure(m, live)
    row = {"tag": tag, "base": structure["base"], "supers": structure["supers"], "super_less": structure["super_less"],
           "giant": structure["giant"], "self_miss": measure_self_miss(m, context, live)}
    if do_ndcg:
        values = measure_ndcg(m, context, id_map, ceiling_live=sorted(live))
        row.update(ndcg=values[0], recall=values[1], mrr=values[2], ceiling=values[3])
    row["structural"] = structural_metrics(m, live, id_map, qrels if do_ndcg else {})
    return row


rows = [snapshot(manager, live_ids, id_to_docid, "churned (no maint.)" if no_maintenance else "churned")]
save_structure(manager, "churned", f"after {rounds} rounds x {churn_k}")
id_maps["churned"] = {str(k): v for k, v in id_to_docid.items()}
if no_maintenance:                                   # ablation only: ONE repair pass on the unmaintained index
    current_phase[0] = "final"
    repair_entry = observed_maintenance_cycle(manager, "final")
    secondary_reassignment(manager)
    rows.append(snapshot(manager, live_ids, id_to_docid, "churned (+1 maintenance)"))
    save_structure(manager, "churned_repaired", "after the one repair pass (ablation)")
print("rebuilding a fresh index on the surviving docs ...")
start_time = time.perf_counter()
current_phase[0] = "build-fresh"
fresh = build_index(manager.global_packed_doc_matrix[torch.tensor(live_sorted, dtype=torch.int64, device=device)], len(live_sorted))
fresh_id_to_docid = {j: id_to_docid[live_sorted[j]] for j in range(len(live_sorted))}
print(f"rebuilt in {time.perf_counter()-start_time:.0f}s\n")
rows.append(snapshot(fresh, set(range(len(live_sorted))), fresh_id_to_docid, "fresh rebuild"))
save_structure(fresh, "fresh", "fresh rebuild on the surviving docs")
id_maps["fresh"] = {str(k): v for k, v in fresh_id_to_docid.items()}
json.dump(id_maps, open(f"bench_tmp/churn_structure_{run_tag}_idmap.json", "w"))
print(f"saved doc-slot -> corpus-id maps -> bench_tmp/churn_structure_{run_tag}_idmap.json")


def format_value(row, key):
    value = row.get(key)
    if value is None:
        return "-"
    if key in ("self_miss", "ceiling"):
        return f"{value:.1%}"
    if key in ("base", "supers", "super_less", "giant"):
        return f"{value}"
    return f"{value:.3f}"


metric_keys = ["base", "supers", "super_less", "giant", "self_miss"] + (["ndcg", "recall", "mrr", "ceiling"] if do_ndcg else [])
header = f"{'metric':>14} | " + " | ".join(f"{r['tag']:>24}" for r in rows)
print(header); print("-" * len(header))
for key in metric_keys:
    print(f"{key:>14} | " + " | ".join(f"{format_value(r, key):>24}" for r in rows))
print("\n-- query-less structural integrity (compare RAW capture/co-location: lift is inflated by cluster count) --")
for key in ("capture", "capture_lift", "coloc", "coloc_lift", "sil_margin", "sil_pct_right"):
    values = [r["structural"].get(key) for r in rows]
    if all(v is None for v in values):
        continue
    print(f"{key:>14} | " + " | ".join(f"{(('%.3f' % v) if v is not None else '-'):>24}" for v in values))

# ------------------------------------------------------------------ maintenance summary
churn_cycles = [e for e in maintenance_log if e["phase"] == "churn"]
print(f"\n-- natural maintenance during churn: {len(churn_cycles)} cycles --")
for key in ACTION_KEYS:
    print(f"    {key:>30}: {sum(e['actions'][key] for e in churn_cycles)}")
if cycle_probe_on and do_ndcg and cycle_log:
    deltas = [e["after"]["ndcg"] - e["before"]["ndcg"] for e in cycle_log]
    print(f"  per-cycle nDCG@10 change (after - before): mean {sum(deltas)/len(deltas):+.4f} | "
          f"improved {sum(d > 0 for d in deltas)} · unchanged {sum(d == 0 for d in deltas)} · worsened {sum(d < 0 for d in deltas)} | "
          f"min {min(deltas):+.3f} max {max(deltas):+.3f}")
if no_maintenance:
    print("  final repair pass (ablation): " + describe_actions(repair_entry["actions"]))

json.dump({"config": {"seed": seed, "data": data_spec, "budget": budget_docs, "open_supers": open_supers,
                      "soft_routing": use_secondaries, "no_maintenance": bool(no_maintenance), "base_n": base_n_effective,
                      "rounds": rounds, "churn_k": churn_k, "epoch_threshold": epoch_threshold, "tag": run_tag},
           "provenance": provenance, "base": base_probe, "per_round": per_round_log, "cycles": cycle_log,
           "rows": rows, "maintenance_log": maintenance_log},
          open(f"bench_tmp/churn_analysis_{run_tag}.json", "w"), default=str, indent=1)
print(f"\nsaved analysis -> bench_tmp/churn_analysis_{run_tag}.json")

fresh_row = rows[-1]
if do_ndcg and not no_round_ndcg:
    churned_ndcg = [base_probe["ndcg"]] + [entry["ndcg"] for entry in per_round_log]
    plotted = [v for v in churned_ndcg + [fresh_row["ndcg"]] if v is not None]
    curve_path = f"churn_curve_data_{run_tag}.json"
    json.dump({"turnover": [0.0] + [entry["round"] * churn_k / max(base_n_effective, 1) for entry in per_round_log],
               "churned_ndcg": churned_ndcg,
               "churned_recall": [base_probe["recall"]] + [entry["recall"] for entry in per_round_log],
               "churned_self_miss": [base_probe["self_miss"]] + [entry["self_miss"] for entry in per_round_log],
               "fresh_ndcg": fresh_row["ndcg"], "fresh_recall": fresh_row.get("recall"), "base_ndcg": base_probe["ndcg"],
               "turnover_total": rounds * churn_k / max(base_n_effective, 1),
               "ylim": [round(min(plotted) - 0.03, 2), round(max(plotted) + 0.03, 2)],
               "no_maintenance": bool(no_maintenance), "commit": provenance["commit"], "seed": seed},
              open(curve_path, "w"), indent=1)
    print(f"saved figure data -> {curve_path}  (render: python -m scripts.plot_churn_curve {curve_path})")
print("\ndone.")
