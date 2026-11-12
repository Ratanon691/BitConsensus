"""Memory-bounded, resumable BEIR encoder — safe on an 8 GB laptop.

The freeze you hit at ~100k is RAM exhaustion during encoding. This never holds more than one
small chunk of embeddings in memory: it encodes `--chunk` docs at a time, writes each chunk to
its own shard file on disk, frees it, and moves on. It is resumable (existing shards are
skipped) and self-protecting (it refuses to load the model if the machine has too little free
RAM, so it can't freeze you — override with --force only if you know what you're doing).

Workflow:
    # 1) encode (safe; writes shards to dataset/<name>/enc_shards/)
    .venv/bin/python -m scripts.encode_corpus dataset/quora --sample 40000 --chunk 1500
    # 2) merge shards into the cache files the eval scripts expect (do when RAM allows / on GPU)
    .venv/bin/python -m scripts.encode_corpus dataset/quora --merge

Outputs after --merge (same names/format as the SciFact caches):
    <dir>/packed_corpus.pt  dense_corpus.pt  packed_queries.pt  dense_queries.pt
    <dir>/sample_ids.json   (the doc-id order, so results map back to corpus ids)

RAM guard: needs ~2.5 GB reclaimable to load MiniLM+torch. Right now yours is far below that
(swap ~73% used) — free memory first, or wait for the GPU farm. The script tells you.
"""
import os
import re
import sys
import json
import glob
import subprocess

DIR = sys.argv[1] if len(sys.argv) > 1 else None
FLAGS = sys.argv[2:]
SAMPLE = int(FLAGS[FLAGS.index("--sample") + 1]) if "--sample" in FLAGS else 0
CHUNK = int(FLAGS[FLAGS.index("--chunk") + 1]) if "--chunk" in FLAGS else 1500
SEED = int(FLAGS[FLAGS.index("--seed") + 1]) if "--seed" in FLAGS else 42
SPLIT = FLAGS[FLAGS.index("--split") + 1] if "--split" in FLAGS else "test"
MERGE = "--merge" in FLAGS
FORCE = "--force" in FLAGS
MIN_RECLAIMABLE_GB = 2.5

SHARD_DIR = f"{DIR}/enc_shards"


def reclaimable_gb():
    """macOS: free + inactive + purgeable pages, in GB. Reads the real page size
    (16 KB on Apple Silicon, 4 KB on Intel) from vm_stat's header — do NOT hardcode."""
    try:
        out = subprocess.check_output(["vm_stat"]).decode()
        m = re.search(r"page size of (\d+) bytes", out)
        page = int(m.group(1)) if m else 4096
        pages = {}
        for line in out.splitlines():
            for key in ("Pages free", "Pages inactive", "Pages purgeable"):
                if line.startswith(key):
                    pages[key] = int(line.split(":")[1].strip().rstrip("."))
        return sum(pages.values()) * page / 1073741824
    except Exception:
        return 99.0  # non-macOS: skip the guard


def merge():
    import torch
    for kind in ("packed_c", "dense_c", "packed_q", "dense_q"):
        shards = sorted(glob.glob(f"{SHARD_DIR}/{kind}_*.pt"))
        if not shards:
            print(f"  {kind}: no shards, skipping")
            continue
        merged = torch.cat([torch.load(s, weights_only=True) for s in shards], dim=0)
        name = {"packed_c": "packed_corpus", "dense_c": "dense_corpus",
                "packed_q": "packed_queries", "dense_q": "dense_queries"}[kind]
        torch.save(merged, f"{DIR}/{name}.pt")
        print(f"  {kind}: {len(shards)} shards -> {DIR}/{name}.pt  shape={tuple(merged.shape)}")
    print("merge done.")


def encode_stream(enc, texts, prefix):
    import torch
    n_chunks = (len(texts) + CHUNK - 1) // CHUNK
    for ci in range(n_chunks):
        pk = f"{SHARD_DIR}/packed_{prefix}_{ci:05d}.pt"
        dn = f"{SHARD_DIR}/dense_{prefix}_{ci:05d}.pt"
        if os.path.exists(pk) and os.path.exists(dn):
            continue                                   # resume: already done
        chunk = texts[ci * CHUNK:(ci + 1) * CHUNK]
        dense = enc.model.encode(chunk, convert_to_tensor=True, show_progress_bar=False)
        hv = torch.matmul(dense, enc.projection_matrix)
        from src.utils.bitops import packing_bits_batch
        packed = packing_bits_batch((hv > 0).to(torch.bool))
        torch.save(packed.cpu(), pk)
        torch.save(dense.cpu(), dn)
        del chunk, dense, hv, packed
        if hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()
        import gc
        gc.collect()
        print(f"  {prefix}: chunk {ci+1}/{n_chunks} done ({(ci+1)*CHUNK if ci+1<n_chunks else len(texts)}/{len(texts)})")


if DIR is None:
    print(__doc__)
    sys.exit(0)

os.makedirs(SHARD_DIR, exist_ok=True)

if MERGE:
    merge()
    sys.exit(0)

# --- RAM guard: refuse to load the model if the machine would thrash ---
avail = reclaimable_gb()
print(f"reclaimable RAM ≈ {avail:.2f} GB (need ≥ {MIN_RECLAIMABLE_GB} to load MiniLM safely)")
if avail < MIN_RECLAIMABLE_GB and not FORCE:
    print("ABORT: not enough free memory — encoding now would risk freezing the machine.")
    print("Close apps to free RAM (target: swap not full, ≥2.5 GB reclaimable), or wait for GPU.")
    print("Shards written so far are kept; re-run to resume. (--force overrides, at your own risk.)")
    sys.exit(1)

os.environ["HF_HUB_OFFLINE"] = "1"
from scripts.beir_data import load_beir, sample_corpus

print(f"loading {DIR} (split={SPLIT})...")
corpus_ids, corpus_texts, query_ids, query_texts, qrels = load_beir(DIR, SPLIT)
print(f"  corpus {len(corpus_ids)} | queries {len(query_ids)}")

if SAMPLE and SAMPLE < len(corpus_ids):
    corpus_ids, corpus_texts = sample_corpus(corpus_ids, corpus_texts, qrels, SAMPLE, SEED)
    print(f"  sampled corpus -> {len(corpus_ids)} docs")

json.dump({"corpus_ids": corpus_ids, "query_ids": query_ids},
          open(f"{DIR}/sample_ids.json", "w"))

from src.encoder import HVEncoder
print("loading encoder (this is the memory-heavy step)...")
enc = HVEncoder()
print(f"encoding in chunks of {CHUNK} (resumable; shards -> {SHARD_DIR}/)")
encode_stream(enc, corpus_texts, "c")
encode_stream(enc, query_texts, "q")
print("\nencoding complete. Merge when ready:")
print(f"  .venv/bin/python -m scripts.encode_corpus {DIR} --merge")
