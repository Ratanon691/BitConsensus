"""
SPEED (Chapter 4.5.2): CPU vs GPU cost of BitConsensus on ONE harness, with the FINAL PROPOSED DESIGN at its
operating point and natural production behaviour. Run the same command once per device.

Every number comes from the natural run itself -- nothing is inserted twice and no maintenance cycle is ever
forced:
  1. full build   -- warm-up (40%) -> maintenance_cycle -> flat-interval stream (== live_ingestion, every
                     epoch_threshold docs: maintenance_cycle + secondary_reassignment), timed end to end,
                     plus the warm-up phase on its own.
  2. ingestion    -- per-document routing (doc_routing) timed for EVERY streamed document: mean/P50/P95/P99,
                     early-10% vs late-10% (routing is O(#base) so it grows), and stream throughput INCLUDING
                     the maintenance the stream triggered.
  3. maintenance  -- every natural cycle the stream fired (maintenance_cycle + secondary_reassignment): count,
                     mean, max, share of stream wall time.
  4. retrieval    -- per-query latency of the proposed route on the NATURAL end state: K=3 entry points
                     (superclusters + super-less bases), SOFT primary+secondary pooling, 5000 unique docs,
                     then Hamming ranking of the gathered docs. mean/P50/P95/P99 and queries/sec.
  (GPU work is synchronised around every timed region so wall-clock numbers are real.)

HOW TO RUN (the SAME command on each device)
  GPU:  python -m scripts.speed_benchmark_script \
            --data=cqa:dataset/cqadupstack/android,dataset/cqadupstack/english,dataset/cqadupstack/gaming --n=100000
  CPU:  CUDA_VISIBLE_DEVICES="" python -m scripts.speed_benchmark_script \
            --data=cqa:dataset/cqadupstack/android,dataset/cqadupstack/english,dataset/cqadupstack/gaming --n=100000
  CUDA_VISIBLE_DEVICES="" hides the GPU, so src/config.py falls back to CPU; nothing else changes.
  --load=<checkpoint> skips the build and times retrieval only (ingestion/maintenance/build reported n/a).
  --threads=N pins torch's intra-op threads (CPU arm only). On a container whose CPU quota is below the visible
  core count, the default thread count oversubscribes it and every operation stalls: measured on JupyterHub,
  one query-sized scan took 4 ms at 4-8 threads and 162 ms at 16. Always check the CPU threads line printed below.

Each run saves bench_tmp/speed_<device>_s<seed>.json.
"""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
import sys
import json
import time
import random
import torch

from src.config import device, epoch_threshold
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
use_secondaries = int(get_arg("--hard", "0")) == 0     # SOFT = proposed design; --hard=1 = ablation only
query_sample_size = int(get_arg("--query-sample", "500"))

thread_count = int(get_arg("--threads", "0"))
if thread_count:
    torch.set_num_threads(thread_count)             # CPU arm: oversubscribing a capped container is catastrophic
torch.manual_seed(seed)
print(f"CPU threads: torch.get_num_threads()={torch.get_num_threads()} | "
      f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS', 'unset')} | cores visible={os.cpu_count()}")
print(f"operating point: open-supers={open_supers} budget={budget_documents} "
      f"routing={'SOFT (primary+secondary)' if use_secondaries else 'HARD (primary-only) ABLATION'} | seed={seed} | device={device}\n")


def sync():
    """Wait for async GPU work so wall-clock timing is real (CUDA / MPS ops are lazy)."""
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


# ---------------------------------------------------------------- data loading (same loader as the static eval)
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
    raise SystemExit(f"unknown --data={spec} (use agnews or cqa:dir1,dir2,...)")


# ---------------------------------------------------------------- the natural build, fully timed
def build_timed(packed_corpus):
    from src.manager import Manager
    from src.utils.warm_up_func import warm_up_pipeline
    from src.utils.maintenance_func import maintenance_cycle, secondary_reassignment
    from src.utils.live_ingestion import doc_routing

    packed_on_device = packed_corpus.to(device)
    warmup_count = int(0.4 * packed_on_device.shape[0])
    manager = Manager()
    print(f"building on {device}: warm-up {warmup_count} -> maintenance -> stream "
          f"{packed_on_device.shape[0] - warmup_count} (flat interval {epoch_threshold}) ...", flush=True)

    sync(); build_start = time.perf_counter()
    warm_up_pipeline(manager, packed_on_device[:warmup_count])
    maintenance_cycle(manager)
    sync(); warmup_seconds = time.perf_counter() - build_start

    routing_ms, maintenance_ms = [], []
    stream_start = time.perf_counter()
    for packed_doc in packed_on_device[warmup_count:]:           # == live_ingestion, instrumented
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
    sync()
    stream_seconds = time.perf_counter() - stream_start
    full_build_seconds = time.perf_counter() - build_start        # NATURAL end state: no flush, no settle
    print(f"  build done in {full_build_seconds:.1f} s", flush=True)
    return manager, {"warmup_seconds": warmup_seconds, "stream_seconds": stream_seconds,
                     "full_build_seconds": full_build_seconds, "stream_documents": len(routing_ms),
                     "routing_ms": routing_ms, "maintenance_ms": maintenance_ms}


if load_path:
    from tools.manager_checkpoint import load_manager
    print(f"loading manager from {load_path} on {device} -- valid ONLY if built by commit {provenance['commit']}", flush=True)
    manager = load_manager(load_path, device=device)
    packed_corpus, query_packed = load_corpus_and_queries(data_spec, int(manager.global_doc_count))
    build = None
else:
    packed_corpus, query_packed = load_corpus_and_queries(data_spec, target_n)
    manager, build = build_timed(packed_corpus)
    if save_path:
        from tools.manager_checkpoint import save_manager
        save_manager(manager, save_path, note=f"speed build {data_spec} N={int(manager.global_doc_count)} commit={provenance['commit']} seed={seed}")
        print(f"saved -> {save_path}", flush=True)
assert_int16_accumulator(manager)

corpus_n = int(manager.global_doc_count)
active_base_count = sum(1 for b in range(manager.max_base_cluster_idx)
                        if manager.base_cluster_list[b] is not None and int(manager.base_doc_count_tensor[b]) > 0)
print(f"ready: N={corpus_n} | active base clusters={active_base_count} | superclusters={len(manager.top_down_map)} | "
      f"super-less={len(manager.super_less_base_cluster)}", flush=True)


# ---------------------------------------------------------------- retrieval on the natural end state
super_ids = list(manager.top_down_map.keys())
super_less_ids = list(manager.super_less_base_cluster)
width, dtype = manager.global_packed_doc_matrix.shape[1], manager.global_packed_doc_matrix.dtype
entry_centroids = torch.cat([
    manager.packed_sup_centroid_matrix[torch.tensor(super_ids, dtype=torch.int64, device=device)]
    if super_ids else torch.empty((0, width), dtype=dtype, device=device),
    manager.packed_base_centroid_matrix[torch.tensor(super_less_ids, dtype=torch.int64, device=device)]
    if super_less_ids else torch.empty((0, width), dtype=dtype, device=device)])
entry_children = [manager.top_down_map[s] for s in super_ids] + [[b] for b in super_less_ids]


def retrieve(query_vector):
    """The proposed route + Hamming ranking of the gathered docs (the full per-query work)."""
    entry_distance = hamming_weight(torch.bitwise_xor(query_vector, entry_centroids))
    chosen = torch.topk(entry_distance, min(open_supers, entry_centroids.shape[0]), largest=False).indices.tolist()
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
        if len(opened) >= budget_documents:
            break
    opened_tensor = torch.tensor(list(opened), dtype=torch.int64, device=device)
    distance = hamming_weight(torch.bitwise_xor(query_vector, manager.global_packed_doc_matrix[opened_tensor]))
    return torch.sort(distance), len(opened)


if query_packed is not None:
    order = list(range(query_packed.shape[0])); random.Random(7).shuffle(order)
    queries = query_packed[torch.tensor(order[:query_sample_size], dtype=torch.int64)].to(device)
    query_note = f"judged queries, sample {queries.shape[0]}"
else:
    rows = random.Random(7).sample(range(corpus_n), min(query_sample_size, corpus_n))
    queries = manager.global_packed_doc_matrix[torch.tensor(rows, dtype=torch.int64, device=device)]
    query_note = f"self-query sample {queries.shape[0]} (no qrels)"

print("\nmeasuring retrieval latency ...", flush=True)
retrieve(queries[0])                                              # warm-up (kernels/caches), not timed
retrieval_ms, scanned = [], []
sync(); retrieval_start = time.perf_counter()
for query_index in range(queries.shape[0]):
    sync(); start = time.perf_counter()
    _, scanned_count = retrieve(queries[query_index])
    sync(); retrieval_ms.append((time.perf_counter() - start) * 1000.0)
    scanned.append(scanned_count)
retrieval_seconds = time.perf_counter() - retrieval_start


# ---------------------------------------------------------------- summary
device_name = str(device)
if device.type == "cuda":
    try:
        device_name = f"cuda:{torch.cuda.get_device_name(0)}"
    except Exception:
        pass

print("\n" + "=" * 78)
print(f"  SPEED  |  device = {device_name}  |  commit {provenance['commit']}  |  seed {seed}")
print("=" * 78)
print(f"  corpus N={corpus_n} | active base clusters={active_base_count} | open-supers={open_supers} budget={budget_documents} "
      f"| {'SOFT' if use_secondaries else 'HARD (ablation)'}")
print("-" * 78)
print(f"  retrieval   | mean {mean(retrieval_ms):7.2f} ms/q | P50 {percentile(retrieval_ms,50):6.2f} | P95 {percentile(retrieval_ms,95):6.2f} | "
      f"P99 {percentile(retrieval_ms,99):6.2f} | {queries.shape[0]/max(retrieval_seconds,1e-9):6.0f} q/s | scanned {mean(scanned):.0f} docs/q ({query_note})")
result = {"provenance": provenance, "device": device_name, "seed": seed, "data": data_spec, "corpus_n": corpus_n,
          "active_base_clusters": active_base_count, "open_supers": open_supers, "budget": budget_documents,
          "soft_routing": use_secondaries,
          "retrieval": {"mean_ms": mean(retrieval_ms), "p50_ms": percentile(retrieval_ms, 50),
                        "p95_ms": percentile(retrieval_ms, 95), "p99_ms": percentile(retrieval_ms, 99),
                        "queries_per_second": queries.shape[0] / max(retrieval_seconds, 1e-9),
                        "scanned_docs_per_query": mean(scanned), "queries": query_note}}
if build is not None:
    routing_ms, maintenance_ms = build["routing_ms"], build["maintenance_ms"]
    tenth = max(1, len(routing_ms) // 10)
    early, late = routing_ms[:tenth], routing_ms[-tenth:]
    print(f"  ingestion   | routing mean {mean(routing_ms):6.2f} ms/doc | P50 {percentile(routing_ms,50):6.2f} | "
          f"P95 {percentile(routing_ms,95):6.2f} | P99 {percentile(routing_ms,99):6.2f} | "
          f"{1000.0/max(mean(routing_ms),1e-9):5.0f} doc/s routing only")
    print(f"              | first 10% {mean(early):.2f} -> last 10% {mean(late):.2f} ms/doc ({mean(late)/max(mean(early),1e-9):.2f}x) | "
          f"stream incl. maintenance {build['stream_documents']/max(build['stream_seconds'],1e-9):.0f} doc/s")
    print(f"  maintenance | {len(maintenance_ms)} natural cycles | mean {mean(maintenance_ms)/1000:.2f} s | "
          f"max {max(maintenance_ms, default=0)/1000:.2f} s | {sum(maintenance_ms)/1000/max(build['stream_seconds'],1e-9):.0%} of stream time")
    print(f"  build       | full {build['full_build_seconds']:.1f} s ({build['full_build_seconds']/60:.1f} min) | "
          f"warm-up {build['warmup_seconds']:.1f} s | stream {build['stream_seconds']:.1f} s")
    result.update(
        ingestion={"routing_mean_ms": mean(routing_ms), "routing_p50_ms": percentile(routing_ms, 50),
                   "routing_p95_ms": percentile(routing_ms, 95), "routing_p99_ms": percentile(routing_ms, 99),
                   "routing_first10_ms": mean(early), "routing_last10_ms": mean(late),
                   "routing_docs_per_second": 1000.0 / max(mean(routing_ms), 1e-9),
                   "stream_docs_per_second_including_maintenance": build["stream_documents"] / max(build["stream_seconds"], 1e-9)},
        maintenance={"cycles": len(maintenance_ms), "mean_seconds": mean(maintenance_ms) / 1000,
                     "max_seconds": max(maintenance_ms, default=0) / 1000,
                     "share_of_stream": sum(maintenance_ms) / 1000 / max(build["stream_seconds"], 1e-9)},
        build={k: build[k] for k in ("warmup_seconds", "stream_seconds", "full_build_seconds", "stream_documents")})
else:
    print("  ingestion / maintenance / build | n/a (loaded a checkpoint; drop --load to time the natural build)")
print("=" * 78)

os.makedirs("bench_tmp", exist_ok=True)
device_tag = device.type + (("-" + torch.cuda.get_device_name(0).replace(" ", "_")) if device.type == "cuda" else "")
result_path = f"bench_tmp/speed_{device_tag}_s{seed}.json"
json.dump(result, open(result_path, "w"), indent=1)
print(f"saved -> {result_path}\ndone.")
