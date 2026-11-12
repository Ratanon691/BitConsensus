"""
BATCHED RETRIEVAL SPEED (Chapter 4.5.2 companion): how much of BitConsensus's per-query cost is the
retrieval work itself and how much is the one-query-at-a-time Python/kernel-launch overhead of the harness.

Queries are independent, so serving them in a batch returns exactly the same documents as serving them one
by one -- unlike ingestion, where each document must see the state the previous one left. The per-query loop
used in Table 4.9 is therefore a property of the measurement harness, not of the design, and this script
quantifies that: it runs the SAME proposed route (K=3 entry points over superclusters + super-less base
clusters, SOFT primary+secondary pooling, 5000-unique-doc budget, Hamming ranking) at several batch sizes
and reports throughput for each, plus a stage breakdown of where the time goes.

Batch size 1 reproduces the Table 4.9 latency; larger batches share one kernel launch per stage across many
queries. The stage breakdown splits each batch into:
  entry+cluster ranking : queries scored against entry centroids, then against the child base centroids
  budget fill           : walking the ranked clusters and unioning doc ids until the budget (stays in Python)
  document scan         : Hamming of every gathered document against its query, then the ranking sort

Memory is reported per batch size as well: the widest padded row (the largest opened set in a block, which every
row is padded to), the size of the gathered [batch, widest row, PACKED_DIM] document block, and -- on CUDA only --
the peak allocation torch actually reached, which also covers the XOR and Hamming temporaries.

It does NOT modify src/ and does NOT mutate the index: every measurement is read-only.

Run (after a speed/static run saved a checkpoint with --save, or let it build one):
  python -m scripts.batch_retrieval_speed_script --load=checkpoints/cqa_100k.pt \
      --data=cqa:dataset/cqadupstack/android,dataset/cqadupstack/english,dataset/cqadupstack/gaming
  CUDA_VISIBLE_DEVICES="" python -m scripts.batch_retrieval_speed_script --load=... --threads=8   # CPU arm
  python -m scripts.batch_retrieval_speed_script --data=cqa:... --n=100000 --save=checkpoints/cqa_100k.pt
Flags: --batches=1,8,32,128 · --repeats=3 (report the median pass; timings on a shared host drift between runs)
       --query-sample=500 · --budget=5000 · --open-supers=3 · --threads=N · --seed=S
"""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
import sys
import json
import time
import random
import torch

from src.config import device, epoch_threshold, D
from src.utils.bitops import hamming_weight
from scripts.provenance import check_design_provenance, assert_int16_accumulator

provenance = check_design_provenance()


def get_arg(flag, default=None):
    return next((a.split("=", 1)[1] for a in sys.argv if a.startswith(flag + "=")), default)


data_spec = get_arg("--data", "cqa:dataset/cqadupstack/android,dataset/cqadupstack/english,dataset/cqadupstack/gaming")
target_n = int(get_arg("--n", "100000"))
load_path = get_arg("--load", None)
save_path = get_arg("--save", None)
seed = int(get_arg("--seed", "0"))
budget_documents = int(get_arg("--budget", "5000"))
open_supers = int(get_arg("--open-supers", "3"))
query_sample_size = int(get_arg("--query-sample", "500"))
batch_sizes = [int(b) for b in get_arg("--batches", "1,8,32,128").split(",")]
repeats = int(get_arg("--repeats", "1"))       # timings on a shared host drift; >1 reports the median run
thread_count = int(get_arg("--threads", "0"))
if thread_count:
    torch.set_num_threads(thread_count)
torch.manual_seed(seed)
print(f"CPU threads: torch.get_num_threads()={torch.get_num_threads()} | device={device}")
print(f"operating point: open-supers={open_supers} budget={budget_documents} routing=SOFT | batches={batch_sizes}\n")


def sync():
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def mean(values):
    return sum(values) / len(values) if values else 0.0


def percentile(values, p):
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(p / 100.0 * len(ordered)))]


# ---------------------------------------------------------------- corpus + queries (same loader as the speed script)
def load_corpus_and_queries(spec, n):
    if spec == "agnews":
        packed = torch.load("dataset/AG_news/packed_10k.pt", weights_only=True)
        if isinstance(packed, dict):
            packed = packed.get("packed", next(iter(packed.values())))
        return packed[:n], None
    if spec.startswith("cqa:"):
        from scripts.beir_data import load_beir
        dirs = spec[4:].split(",")
        packed_corpus = torch.cat([torch.load(f"{d}/packed_corpus.pt", weights_only=True) for d in dirs])[:n]
        packed_query_parts = []
        for d in dirs:
            ids = json.load(open(f"{d}/sample_ids.json"))
            packed_queries = torch.load(f"{d}/packed_queries.pt", weights_only=True)
            _, _, _, _, qrels_raw = load_beir(d)
            for row, query_id in enumerate(ids["query_ids"]):
                if query_id in qrels_raw:
                    packed_query_parts.append(packed_queries[row].unsqueeze(0))
        return packed_corpus, torch.cat(packed_query_parts)
    raise SystemExit(f"unknown --data={spec}")


def build_index(packed_corpus):
    """Production build: warm-up (40%) -> maintenance -> flat-interval stream. Used only when no checkpoint is given."""
    from src.manager import Manager
    from src.utils.warm_up_func import warm_up_pipeline
    from src.utils.maintenance_func import maintenance_cycle, secondary_reassignment
    from src.utils.live_ingestion import doc_routing
    packed_on_device = packed_corpus.to(device)
    warmup_count = int(0.4 * packed_on_device.shape[0])
    manager = Manager()
    print(f"building on {device}: warm-up {warmup_count} -> maintenance -> stream {packed_on_device.shape[0] - warmup_count} ...", flush=True)
    warm_up_pipeline(manager, packed_on_device[:warmup_count])
    maintenance_cycle(manager)
    for packed_doc in packed_on_device[warmup_count:]:
        manager.resize_buffer()
        manager.global_packed_doc_matrix[manager.global_doc_count] = packed_doc
        doc_id = manager.global_doc_count
        manager.global_doc_count += 1
        doc_routing(manager, packed_doc, doc_id)
        manager.doc_insertion += 1
        if manager.doc_insertion >= epoch_threshold:
            maintenance_cycle(manager)
            secondary_reassignment(manager)
            manager.doc_insertion = 0
    return manager


if load_path:
    from tools.manager_checkpoint import load_manager
    print(f"loading manager from {load_path} on {device} -- valid ONLY if built by commit {provenance['commit']}", flush=True)
    manager = load_manager(load_path, device=device)
    packed_corpus, query_packed = load_corpus_and_queries(data_spec, int(manager.global_doc_count))
else:
    packed_corpus, query_packed = load_corpus_and_queries(data_spec, target_n)
    manager = build_index(packed_corpus)
    if save_path:
        from tools.manager_checkpoint import save_manager
        save_manager(manager, save_path, note=f"batch-retrieval build {data_spec} commit={provenance['commit']} seed={seed}")
        print(f"saved -> {save_path}")
assert_int16_accumulator(manager)

corpus_n = int(manager.global_doc_count)
active_base_count = sum(1 for b in range(manager.max_base_cluster_idx)
                        if manager.base_cluster_list[b] is not None and int(manager.base_doc_count_tensor[b]) > 0)
print(f"ready: N={corpus_n} | active base clusters={active_base_count} | superclusters={len(manager.top_down_map)} | "
      f"super-less={len(manager.super_less_base_cluster)}\n")


# ---------------------------------------------------------------- the entry table (identical to the other eval scripts)
super_ids = list(manager.top_down_map.keys())
super_less_ids = list(manager.super_less_base_cluster)
width, dtype = manager.global_packed_doc_matrix.shape[1], manager.global_packed_doc_matrix.dtype
entry_centroids = torch.cat([
    manager.packed_sup_centroid_matrix[torch.tensor(super_ids, dtype=torch.int64, device=device)]
    if super_ids else torch.empty((0, width), dtype=dtype, device=device),
    manager.packed_base_centroid_matrix[torch.tensor(super_less_ids, dtype=torch.int64, device=device)]
    if super_less_ids else torch.empty((0, width), dtype=dtype, device=device)])
entry_children = [manager.top_down_map[s] for s in super_ids] + [[b] for b in super_less_ids]
entry_count = entry_centroids.shape[0]

if query_packed is not None:
    order = list(range(query_packed.shape[0])); random.Random(7).shuffle(order)
    queries = query_packed[torch.tensor(order[:query_sample_size], dtype=torch.int64)].to(device)
    query_note = f"judged queries, sample {queries.shape[0]}"
else:
    rows = random.Random(7).sample(range(corpus_n), min(query_sample_size, corpus_n))
    queries = manager.global_packed_doc_matrix[torch.tensor(rows, dtype=torch.int64, device=device)]
    query_note = f"self-query sample {queries.shape[0]} (no qrels)"


def retrieve_batch(query_block, timings=None):
    """The proposed route for a block of queries at once. Returns the opened-document counts.
    Identical results to serving the block one query at a time; only the tensor calls are shared."""
    block_size = query_block.shape[0]

    sync(); stage_start = time.perf_counter()
    entry_distance = hamming_weight(torch.bitwise_xor(query_block.unsqueeze(1), entry_centroids.unsqueeze(0)))
    chosen_entries = torch.topk(entry_distance, min(open_supers, entry_count), largest=False).indices    # [B, K]
    candidate_lists = []
    for row in chosen_entries.tolist():
        clusters = []
        for entry in row:
            clusters.extend(entry_children[entry])
        candidate_lists.append(clusters)
    widest = max(len(c) for c in candidate_lists)
    candidate_matrix = torch.zeros((block_size, widest), dtype=torch.int64, device=device)
    candidate_valid = torch.zeros((block_size, widest), dtype=torch.bool, device=device)
    for row, clusters in enumerate(candidate_lists):
        candidate_matrix[row, :len(clusters)] = torch.tensor(clusters, dtype=torch.int64, device=device)
        candidate_valid[row, :len(clusters)] = True
    cluster_distance = hamming_weight(torch.bitwise_xor(
        query_block.unsqueeze(1), manager.packed_base_centroid_matrix[candidate_matrix]))
    cluster_distance = torch.where(candidate_valid, cluster_distance, torch.full_like(cluster_distance, D + 1))
    ranked_clusters = torch.gather(candidate_matrix, 1, torch.argsort(cluster_distance, dim=1))
    ranked_valid = torch.gather(candidate_valid, 1, torch.argsort(cluster_distance, dim=1))
    sync()
    if timings is not None:
        timings["ranking"] += time.perf_counter() - stage_start

    stage_start = time.perf_counter()
    opened_per_query = []
    for row in range(block_size):
        opened = set()
        for position, cluster_id in enumerate(ranked_clusters[row].tolist()):
            if not ranked_valid[row, position]:
                break
            cluster = manager.base_cluster_list[cluster_id]
            opened.update(cluster.doc_ids_list)
            opened.update(cluster.secondary_doc_ids_list)
            if len(opened) >= budget_documents:
                break
        opened_per_query.append(list(opened))
    if timings is not None:
        timings["budget_fill"] += time.perf_counter() - stage_start

    sync(); stage_start = time.perf_counter()
    longest = max(len(o) for o in opened_per_query)
    if timings is not None:
        timings["widest_padded_row"] = max(timings.get("widest_padded_row", 0), longest)
    doc_ids = torch.zeros((block_size, longest), dtype=torch.int64, device=device)
    doc_valid = torch.zeros((block_size, longest), dtype=torch.bool, device=device)
    for row, opened in enumerate(opened_per_query):
        doc_ids[row, :len(opened)] = torch.tensor(opened, dtype=torch.int64, device=device)
        doc_valid[row, :len(opened)] = True
    distance = hamming_weight(torch.bitwise_xor(query_block.unsqueeze(1), manager.global_packed_doc_matrix[doc_ids]))
    distance = torch.where(doc_valid, distance, torch.full_like(distance, D + 1))
    torch.sort(distance, dim=1)
    sync()
    if timings is not None:
        timings["document_scan"] += time.perf_counter() - stage_start
    return [len(o) for o in opened_per_query]


print("measuring ...", flush=True)
results = {}


def measure_batch_size(batch_size):
    """One timed pass over the whole query sample at this batch size."""
    retrieve_batch(queries[:min(batch_size, queries.shape[0])])          # warm-up, not timed
    timings = {"ranking": 0.0, "budget_fill": 0.0, "document_scan": 0.0}
    scanned = []
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    sync(); run_start = time.perf_counter()
    for start in range(0, queries.shape[0], batch_size):
        scanned.extend(retrieve_batch(queries[start:start + batch_size], timings))
    total_seconds = time.perf_counter() - run_start
    peak_allocated_mb = torch.cuda.max_memory_allocated() / 1e6 if device.type == "cuda" else None
    widest_row = timings.pop("widest_padded_row", 0)
    # the gathered document block is [batch, widest row, PACKED_DIM] int64: the tensor the scan must hold
    gather_mb = batch_size * widest_row * manager.global_packed_doc_matrix.shape[1] * 8 / 1e6
    results[batch_size] = {
        "widest_padded_row": widest_row,
        "gathered_block_mb": gather_mb,
        "peak_allocated_mb": peak_allocated_mb,
        "ms_per_query": total_seconds / queries.shape[0] * 1000.0,
        "queries_per_second": queries.shape[0] / max(total_seconds, 1e-9),
        "scanned_docs_per_query": mean(scanned),
        "stage_share": {stage: value / max(total_seconds, 1e-9) for stage, value in timings.items()},
        "stage_ms_per_query": {stage: value / queries.shape[0] * 1000.0 for stage, value in timings.items()},
    }
    return results[batch_size]


for batch_size in batch_sizes:
    passes = [measure_batch_size(batch_size) for _ in range(repeats)]
    row = sorted(passes, key=lambda r: r["ms_per_query"])[len(passes) // 2]      # median pass
    row["repeats"] = repeats
    row["ms_per_query_all_passes"] = [round(p["ms_per_query"], 3) for p in passes]
    results[batch_size] = row
    peak_text = f" · peak {row['peak_allocated_mb']:7.1f} MB" if row["peak_allocated_mb"] else ""
    spread = ""
    if repeats > 1:
        fastest, slowest = min(row["ms_per_query_all_passes"]), max(row["ms_per_query_all_passes"])
        spread = f" | {repeats} passes {fastest:.2f}-{slowest:.2f} ms"
    print(f"  batch {batch_size:>4} | {row['ms_per_query']:7.2f} ms/query | {row['queries_per_second']:7.0f} q/s | "
          f"ranking {row['stage_ms_per_query']['ranking']:6.2f} ms · budget fill {row['stage_ms_per_query']['budget_fill']:6.2f} ms · "
          f"doc scan {row['stage_ms_per_query']['document_scan']:6.2f} ms | widest row {row['widest_padded_row']:5d} · "
          f"gathered {row['gathered_block_mb']:7.1f} MB{peak_text}{spread}", flush=True)

baseline = results[batch_sizes[0]]["queries_per_second"]
best_size = max(results, key=lambda b: results[b]["queries_per_second"])
best = results[best_size]
device_name = str(device)
if device.type == "cuda":
    try:
        device_name = f"cuda:{torch.cuda.get_device_name(0)}"
    except Exception:
        pass

print("\n" + "=" * 78)
print(f"  BATCHED RETRIEVAL  |  device = {device_name}  |  commit {provenance['commit']}  |  N={corpus_n}")
print("=" * 78)
print(f"  one query at a time : {results[batch_sizes[0]]['ms_per_query']:.2f} ms/query, {baseline:.0f} q/s   ({query_note})")
print(f"  best batch ({best_size:>4})   : {best['ms_per_query']:.2f} ms/query, {best['queries_per_second']:.0f} q/s "
      f"-> {best['queries_per_second']/max(baseline,1e-9):.1f}x the one-at-a-time throughput")
print(f"  where the time goes at batch {best_size}: " + " · ".join(
    f"{stage} {share:.0%}" for stage, share in best["stage_share"].items()))
print(f"  documents scanned per query: {best['scanned_docs_per_query']:.0f}")
print(f"  memory at batch {best_size}: gathered document block {best['gathered_block_mb']:.1f} MB"
      + (f", peak allocated {best['peak_allocated_mb']:.1f} MB" if best["peak_allocated_mb"] else
         " (peak allocation is not tracked on CPU; the gathered block is the dominant term)"))
print("=" * 78)

os.makedirs("bench_tmp", exist_ok=True)
device_tag = device.type + (("-" + torch.cuda.get_device_name(0).replace(" ", "_")) if device.type == "cuda" else "")
result_path = f"bench_tmp/batch_retrieval_{device_tag}_s{seed}.json"
json.dump({"provenance": provenance, "device": device_name, "corpus_n": corpus_n, "queries": query_note,
           "active_base_clusters": active_base_count, "open_supers": open_supers, "budget": budget_documents,
           "threads": torch.get_num_threads(), "results": {str(k): v for k, v in results.items()}},
          open(result_path, "w"), indent=1)
print(f"saved -> {result_path}\ndone.")
