"""
Measure the REAL memory footprint of BitConsensus vs FAISS Flat, FAISS HNSW (float), FAISS IVF (float),
and binary HNSW, at a given corpus size N.

Motivation: BitConsensus stores each document as a compact packed binary hypervector
(PACKED_DIM=80 int64 = 640 bytes/doc, ~64x smaller than a raw 5120-float vector), but it also
carries overhead the graph indexes don't have: per-cluster accumulator + mask matrices (each
D=5120 wide), pre-allocated (over-sized) buffers, and Python bookkeeping (every doc's id lives
in a cluster's doc_ids_list, every secondary membership in a secondary_doc_ids_list). This script
adds up ALL of it so we can say honestly whether the overhead eats the binary-vector advantage.

The index is built with the PROPOSED DESIGN at the operating point, natural production behaviour:
warm_up_pipeline (40%) -> maintenance_cycle -> live_ingestion (flat epoch_threshold interval from
src/config.py, maintenance_cycle + secondary_reassignment each epoch). Nothing extra, nothing forced.
Memory does not depend on the query-time knobs (K=3 entries, budget 5000), so none are set here.

What it reports for BitConsensus:
  - the src provenance (git commit, uncommitted src changes, and a check that the two design fixes
    are present: end-of-cycle derive_supercluster, int16 accumulator after buffer growth)
  - every manager tensor (name, shape, dtype, bytes), largest first
  - the Python structures (cluster objects + doc_ids_lists + secondary lists + maps + queues),
    measured recursively (including __slots__ objects such as the BaseCluster dataclass)
  - ALLOCATED total (what actually sits in memory, including empty pre-allocated buffer rows)
  - TRIMMED / data-only total (every tensor cut to the rows that hold data; derived per tensor
    from its real dtype and shape, nothing hardcoded)
And for FAISS it serializes each index and reports its size (~ the in-memory core-data size).

Run (concatenates the given corpus dirs, takes the first N docs; each dir needs
packed_corpus.pt and, for the FAISS baselines, dense_corpus.pt):
    python -m scripts.memory_footprint_script dataset/cqadupstack/android,dataset/cqadupstack/english,dataset/cqadupstack/gaming 100000
    python -m scripts.memory_footprint_script <dirs> <N> --seed=1        # default seed is 0
    python -m scripts.memory_footprint_script <dirs> <N> --no-faiss     # BitConsensus only
    python -m scripts.memory_footprint_script <dirs> <N> --save=checkpoints/cqa_100k.pt   # build once, save the manager
    python -m scripts.memory_footprint_script <dirs> <N> --load=checkpoints/cqa_100k.pt   # reload (must be built by the SAME commit)
Note: on macOS faiss + torch can segfault in one process (duplicate libomp). On the Linux GPU
box this runs fine in one process; if it ever segfaults, add --no-faiss and run FAISS separately.
"""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
import sys

corpus_dirs = sys.argv[1].split(",") if len(sys.argv) > 1 else ["dataset/cqadupstack/gaming"]
target_document_count = int(sys.argv[2]) if len(sys.argv) > 2 else 100_000
measure_faiss = "--no-faiss" not in sys.argv
save_path = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--save=")), None)
load_path = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--load=")), None)
seed = int(next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--seed=")), "0"))
MB = 1_000_000

import torch
from src.config import D, PACKED_DIM, device, epoch_threshold
from src.manager import Manager
from src.utils.warm_up_func import warm_up_pipeline
from src.utils.maintenance_func import maintenance_cycle
from src.utils.live_ingestion import live_ingestion
from scripts.provenance import check_design_provenance, assert_int16_accumulator


# ---------------------------------------------------------------- provenance: which src is this?
provenance = check_design_provenance()
commit_hash = provenance["commit"]
print(f"seed={seed}\n")


def tensor_bytes(t: torch.Tensor) -> int:
    return t.element_size() * t.nelement()


def deep_sizeof(obj, already_seen=None) -> int:
    """Recursively size a Python object graph (lists / dicts / sets / plain objects / __slots__
    objects), counting each object once. Torch tensors are charged their real storage bytes."""
    if already_seen is None:
        already_seen = set()
    if id(obj) in already_seen:
        return 0
    already_seen.add(id(obj))
    if isinstance(obj, torch.Tensor):
        return tensor_bytes(obj)
    size = sys.getsizeof(obj)
    if isinstance(obj, dict):
        for key, value in obj.items():
            size += deep_sizeof(key, already_seen) + deep_sizeof(value, already_seen)
    elif isinstance(obj, (list, tuple, set, frozenset)):
        for item in obj:
            size += deep_sizeof(item, already_seen)
    else:
        if hasattr(obj, "__dict__"):
            size += deep_sizeof(vars(obj), already_seen)
        # __slots__ objects (e.g. @dataclass(slots=True) BaseCluster) have no __dict__: walk every slot
        for cls in type(obj).__mro__:
            for slot_name in getattr(cls, "__slots__", ()):
                if slot_name in ("__dict__", "__weakref__") or not hasattr(obj, slot_name):
                    continue
                size += deep_sizeof(getattr(obj, slot_name), already_seen)
    return size


# ---------------------------------------------------------------- load corpus
packed_parts = [torch.load(f"{d}/packed_corpus.pt", weights_only=True) for d in corpus_dirs]
packed_corpus = torch.cat(packed_parts)[:target_document_count]
actual_document_count = packed_corpus.shape[0]
print(f"corpus: {corpus_dirs} | using N={actual_document_count} docs | device={device}")
print(f"(D={D}, PACKED_DIM={PACKED_DIM} -> {PACKED_DIM*8} bytes per packed doc vector)\n")


# ---------------------------------------------------------------- build (or load) BitConsensus
if load_path:
    from tools.manager_checkpoint import load_manager
    print(f"loading BitConsensus manager from {load_path} (no rebuild) -- valid ONLY if it was built by commit {commit_hash}")
    manager = load_manager(load_path, device=device)
    actual_document_count = int(manager.global_doc_count) - len(manager.free_doc_idx)
else:
    torch.manual_seed(seed)                       # pin maintenance randomness -> reproducible structure
    packed_on_device = packed_corpus.to(device)
    warmup_count = int(0.4 * actual_document_count)
    manager = Manager()                           # production defaults; live_ingestion uses config epoch_threshold
    print(f"building BitConsensus (warm-up {warmup_count} -> maintenance -> live ingestion "
          f"{actual_document_count - warmup_count}, flat interval {epoch_threshold})...")
    warm_up_pipeline(manager, packed_on_device[:warmup_count])
    maintenance_cycle(manager)
    live_ingestion(manager, packed_on_device[warmup_count:])   # NATURAL end state: no extra/forced settle
    if save_path:
        from tools.manager_checkpoint import save_manager
        save_manager(manager, save_path, note=f"{','.join(corpus_dirs)} N={actual_document_count} commit={commit_hash} seed={seed}")
        print(f"saved manager checkpoint -> {save_path}  (reload later with --load={save_path})")

assert_int16_accumulator(manager)

# ---------------------------------------------------------------- what is actually in use
live_document_count = int(manager.global_doc_count) - len(manager.free_doc_idx)
active_base_clusters = sum(1 for cluster_id in range(manager.max_base_cluster_idx)
                           if manager.base_cluster_list[cluster_id] is not None
                           and int(manager.base_doc_count_tensor[cluster_id]) > 0)
active_superclusters = len(manager.top_down_map)
super_less_count = len(manager.super_less_base_cluster)

# each tensor's leading axis is one of the three buffers -> the number of rows that hold data
rows_in_use_by_buffer = {
    "doc":   (manager.global_doc_buffer, live_document_count),
    "base":  (manager.base_cluster_buffer, active_base_clusters),
    "super": (manager.supercluster_buffer, active_superclusters),
}
buffer_sizes = [size for size, _ in rows_in_use_by_buffer.values()]
if len(set(buffer_sizes)) != len(buffer_sizes):
    raise SystemExit(f"buffer sizes collide {buffer_sizes}: cannot tell tensor axes apart by shape")

# ---- every manager tensor: allocated bytes and trimmed (data-only) bytes ----
tensor_rows = []
allocated_tensor_bytes = 0
trimmed_tensor_bytes = 0
for name, value in vars(manager).items():
    if not isinstance(value, torch.Tensor):
        continue
    allocated = tensor_bytes(value)
    if value.dim() == 0:                          # calibration constants stored as scalar tensors (sd_ref, ...)
        buffer_kind, trimmed = "const", allocated
    else:
        buffer_kind = next((kind for kind, (size, _) in rows_in_use_by_buffer.items()
                            if value.shape[0] == size), None)
        if buffer_kind is None:
            raise SystemExit(f"tensor {name} {tuple(value.shape)} does not match any buffer: update this script")
        rows_in_use = rows_in_use_by_buffer[buffer_kind][1]
        trimmed = allocated // value.shape[0] * rows_in_use
    allocated_tensor_bytes += allocated
    trimmed_tensor_bytes += trimmed
    tensor_rows.append((name, tuple(value.shape), str(value.dtype).replace("torch.", ""), buffer_kind, allocated, trimmed))
tensor_rows.sort(key=lambda row: -row[4])

# ---- EXHAUSTIVE real total: walk the ENTIRE manager object graph, counting every object
#      once -- tensors, cluster objects + doc_ids_lists + secondary lists, both maps, all free-index
#      sets, both dirty queues, AND every scalar constant. Nothing hand-picked, nothing omitted. ----
bitconsensus_allocated = deep_sizeof(manager)
non_tensor_bytes = bitconsensus_allocated - allocated_tensor_bytes

# itemize the non-tensor state so every structure is individually visible in the report.
# A SHARED seen-set across the items so an object shared between structures is charged once.
itemize_seen = set()
python_structure_bytes = {name: deep_sizeof(getattr(manager, name), itemize_seen) for name in (
    "base_cluster_list", "top_down_map", "bottom_up_map", "super_less_base_cluster",
    "free_base_idx", "free_doc_idx", "orphan_doc", "dirty_learning_queue", "dirty_mature_queue")}
itemized_python = sum(python_structure_bytes.values())
scalars_constants_bytes = non_tensor_bytes - itemized_python

primary_id_count = sum(len(manager.base_cluster_list[c].doc_ids_list) for c in range(manager.max_base_cluster_idx)
                       if manager.base_cluster_list[c] is not None)
secondary_id_count = sum(len(manager.base_cluster_list[c].secondary_doc_ids_list) for c in range(manager.max_base_cluster_idx)
                         if manager.base_cluster_list[c] is not None)

# Size the two identifier lists separately. Each category gets its own seen-set so identifiers shared
# between clusters are charged once within the category; an identifier held by both a primary and a
# secondary list is charged in both, so the two can sum to slightly more than the combined measurement.
live_clusters = [manager.base_cluster_list[c] for c in range(manager.max_base_cluster_idx)
                 if manager.base_cluster_list[c] is not None]
primary_seen, secondary_seen, shared_seen = set(), set(), set()
primary_list_bytes = sum(deep_sizeof(cluster.doc_ids_list, primary_seen) for cluster in live_clusters)
secondary_list_bytes = sum(deep_sizeof(cluster.secondary_doc_ids_list, secondary_seen) for cluster in live_clusters)
# marginal cost of the secondary lists: walk the primary lists first, then charge the secondary lists only
# for what the primaries did not already account for -- what switching secondary assignment on actually adds.
for cluster in live_clusters:
    deep_sizeof(cluster.doc_ids_list, shared_seen)
secondary_marginal_bytes = sum(deep_sizeof(cluster.secondary_doc_ids_list, shared_seen) for cluster in live_clusters)

# trimmed = data-only tensors + the Python structures (Python lists hold only real entries, no buffer slack)
bitconsensus_trimmed = trimmed_tensor_bytes + non_tensor_bytes

print(f"\n=== BitConsensus @ {live_document_count} docs -- TENSORS (largest first; tensors live on {device}) ===")
print(f"  {'name':<42} {'shape':>14} {'dtype':<7} {'axis':<5} {'allocated':>10} {'data-only':>10}")
for name, shape, dtype, buffer_kind, allocated, trimmed in tensor_rows:
    print(f"  {name:<42} {str(shape):>14} {dtype:<7} {buffer_kind:<5} {allocated/MB:7.2f} MB {trimmed/MB:7.2f} MB")
print(f"  {'-- all tensors':<42} {'':>14} {'':<7} {'':<5} {allocated_tensor_bytes/MB:7.2f} MB {trimmed_tensor_bytes/MB:7.2f} MB")

print(f"\n=== NON-TENSOR STATE (every manager structure, measured -- nothing omitted) ===")
for name, size in python_structure_bytes.items():
    print(f"  {name:<42} {size/MB:9.4f} MB")
print(f"  {'scalars/constants/device/obj overhead':<42} {scalars_constants_bytes/MB:9.4f} MB")
print(f"  {'-- all non-tensor state':<42} {non_tensor_bytes/MB:9.4f} MB")
print(f"  (cluster lists hold {primary_id_count} primary + {secondary_id_count} secondary doc ids as Python ints)")
print(f"  {'   of which primary doc_ids_list':<42} {primary_list_bytes/MB:9.4f} MB "
      f"({primary_list_bytes/max(primary_id_count,1):.1f} B/id)")
print(f"  {'   of which secondary_doc_ids_list':<42} {secondary_list_bytes/MB:9.4f} MB "
      f"({secondary_list_bytes/max(secondary_id_count,1):.1f} B/id)")
print(f"  {'   secondary lists, marginal cost':<42} {secondary_marginal_bytes/MB:9.4f} MB "
      f"({secondary_marginal_bytes/max(secondary_id_count,1):.1f} B/id) <- what enabling secondaries adds")

print(f"\n  docs: {live_document_count} live (doc buffer {manager.global_doc_buffer}) | "
      f"base clusters: {active_base_clusters} (buffer {manager.base_cluster_buffer}) | "
      f"superclusters: {active_superclusters} (buffer {manager.supercluster_buffer}) | super-less: {super_less_count}")
print(f"  buffers start at a fixed size (docs 100000, base 500, super 100) and DOUBLE when full, so ALLOCATED "
      f"depends on where N falls relative to a doubling step; TRIMMED does not.")
print(f"  >>> ALLOCATED = {bitconsensus_allocated/MB:.1f} MB = {allocated_tensor_bytes/MB:.1f} (tensors) + {non_tensor_bytes/MB:.1f} (everything else)")
print(f"  >>> TRIMMED   = {bitconsensus_trimmed/MB:.1f} MB = {trimmed_tensor_bytes/MB:.1f} (tensors, data rows only) + {non_tensor_bytes/MB:.1f} (everything else)")
try:
    import resource
    peak_rss_units = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_mb = peak_rss_units / (1024 * 1024 if sys.platform == "darwin" else 1024)   # macOS: bytes, Linux: KB
    print(f"  (whole-process peak RSS incl. Python+torch+libs: {peak_rss_mb:.0f} MB -- a loose upper bound, not comparable)")
except Exception:
    pass

# ---------------------------------------------------------------- FAISS baselines
# Same index configurations as the quality / drift evaluations (M=32, efConstruction=200,
# IVF nlist = min(3% of N, N/40) with an inner-product quantizer). Search-time knobs (efSearch=64,
# nprobe=16) do not change the stored size.
faiss_results = {}
if measure_faiss:
    print("\nbuilding FAISS baselines (Flat float, HNSW float, IVF float, binary HNSW)...")
    import numpy as np
    import faiss
    dense_parts = [torch.load(f"{d}/dense_corpus.pt", weights_only=True) for d in corpus_dirs]
    dense = torch.cat(dense_parts)[:actual_document_count].numpy().astype("float32")
    faiss.normalize_L2(dense)
    float_dim = dense.shape[1]
    packed_bytes = np.ascontiguousarray(packed_corpus.cpu().numpy()).view(np.uint8)   # (N, PACKED_DIM*8)

    flat = faiss.IndexFlatIP(float_dim); flat.add(dense)
    faiss_results[f"FAISS Flat (float {float_dim}, exact)"] = len(faiss.serialize_index(flat))

    hnsw = faiss.IndexHNSWFlat(float_dim, 32); hnsw.hnsw.efConstruction = 200; hnsw.add(dense)
    faiss_results[f"FAISS HNSW (float {float_dim}, M=32)"] = len(faiss.serialize_index(hnsw))

    nlist = max(1, min(int(0.03 * actual_document_count), actual_document_count // 40))
    ivf = faiss.IndexIVFFlat(faiss.IndexFlatIP(float_dim), float_dim, nlist, faiss.METRIC_INNER_PRODUCT)
    ivf.train(dense); ivf.add(dense)
    faiss_results[f"FAISS IVF (float {float_dim}, nlist={nlist})"] = len(faiss.serialize_index(ivf))

    binary_hnsw = faiss.IndexBinaryHNSW(PACKED_DIM * 64, 32); binary_hnsw.hnsw.efConstruction = 200
    binary_hnsw.add(packed_bytes)
    faiss_results[f"Binary HNSW ({PACKED_DIM*64}-bit, M=32)"] = len(faiss.serialize_index_binary(binary_hnsw))

# ---------------------------------------------------------------- the comparison
print(f"\n================  MEMORY @ {live_document_count} docs  (commit {commit_hash}, seed {seed})  ================")
for label, byte_count in faiss_results.items():
    print(f"  {label:<44} {byte_count/MB:8.1f} MB   ({byte_count/actual_document_count:6.0f} B/doc)")
print(f"  {'BitConsensus (allocated, pre-allocated buffers)':<44} {bitconsensus_allocated/MB:8.1f} MB   ({bitconsensus_allocated/live_document_count:6.0f} B/doc)")
print(f"  {'BitConsensus (trimmed, data-only)':<44} {bitconsensus_trimmed/MB:8.1f} MB   ({bitconsensus_trimmed/live_document_count:6.0f} B/doc)")
print(f"\npacked vector alone = {PACKED_DIM*8} B/doc -> everything else in BitConsensus (data-only) = "
      f"{bitconsensus_trimmed/live_document_count - PACKED_DIM*8:.0f} B/doc")
