# BitConsensus

A partition-based vector index for streaming RAG that **measures whether the documents inside a
cluster still belong together**, and uses that measurement to decide where new documents go and
which parts of the structure to repair — so it never has to rebuild itself.

Existing adaptive indexes (SPFresh, Ada-IVF, DeDrift) all decide what to repair from geometry:
partition size, centroid displacement, query frequency. None of them look at the *content* of a
partition. But two partitions can share a centroid and a document count while one is tightly
coherent and the other is incoherent — and a centroid cannot tell them apart. BitConsensus makes
that difference measurable, and acts on it.

---

## Results

Evaluated on CQADupStack (108,520 documents, 3,864 judged queries) under a bounded scan budget of
5,000 documents per query — roughly 5% of the corpus. Mean ± s.d. over seeds 0, 1, 2.

| Index | nDCG@10 | Recall@100 | MRR | Memory / doc |
|---|---|---|---|---|
| FAISS Flat *(exhaustive ceiling)* | 0.522 | 0.829 | 0.519 | 1,536 B |
| FAISS HNSW (float) | 0.520 | 0.825 | 0.517 | 1,808 B |
| FAISS HNSW (binary) | 0.515 | 0.820 | 0.513 | 912 B |
| FAISS IVF | 0.474 | 0.725 | 0.477 | 1,583 B |
| **BitConsensus** | **0.490 ± 0.001** | **0.768 ± 0.001** | **0.492 ± 0.002** | **825 B** |

Three things that cost nothing in the table above but are the actual point:

- **Under concept drift**, BitConsensus's gap to exact search on the newest domain is
  **0.051 nDCG@10**, against **0.154** for a frozen IVF quantizer — without a single global rebuild.
- **Across a 10× document turnover** (400,000 insert + delete operations), the live-set footprint
  stays flat at 26 MB with zero dead slots, where tombstoning would reach ~282 MB. One maintenance
  pass restores a decayed index to parity with a fresh rebuild (0.579 vs 0.578 nDCG@10).
- **Repairs are local.** Over a twelve-cycle build the maintenance routine re-routed 649 ± 63
  documents in total, against the 100,000 a single global rebuild would require.

## How it works

Documents are embedded with `all-MiniLM-L6-v2`, randomly projected to 5,120 dimensions and
binarized, then bit-packed into 80 `int64` words — 640 bytes per vector.

Each cluster keeps an **accumulator**: a per-dimension count of how many of its documents carry a
one there. Two things are read off it:

- the **centroid**, by majority vote — *where* the cluster sits;
- the **signature mask**, by effect size — *what the cluster is about*, marking the dimensions on
  which its documents agree more strongly than chance would produce.

The routing function (**DCDD**) scores an arriving document against a cluster on the dimensions
that cluster's mask marks, weighted against plain Hamming distance by how well established the
mask is — so a young cluster is judged geometrically and a mature one semantically. The same mask
drives the periodic maintenance cycle, which splits clusters whose signature has degraded, merges
undersized ones, and re-derives the two-tier hierarchy.

Before any of that exists, the initial cluster boundary is derived with no labels at all by
**Symmetric Noise Subtraction**, which anchors the unrelated-pair distance distribution
analytically at D/2 (quasi-orthogonality) and subtracts it from the observed mixture.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m scripts.check_env          # ✓/✗ per dependency, then prints the next command
```

A CUDA GPU is strongly recommended. The maintenance cycle is fully vectorized and runs 53× faster
on GPU (3.25 s vs 173.66 s); a full 100,000-document build takes ~9.5 minutes on an A40 against
~1 hour on CPU.

## Reproducing the evaluation

Fetch a BEIR dataset into `dataset/<name>/` (`corpus.jsonl`, `queries.jsonl`, `qrels/<split>.tsv`),
encode it once, then run any experiment against it:

```bash
python -m scripts.encode_corpus dataset/cqadupstack/android --chunk 1500
python -m scripts.encode_corpus dataset/cqadupstack/android --merge
```

```bash
CQA=cqa:dataset/cqadupstack/android,dataset/cqadupstack/english,dataset/cqadupstack/gaming
python -m scripts.ablation_dcdd_script --arm=dcdd --seed=0 --n=100000 --data=$CQA
```

Each experiment writes its results to `bench_tmp/`; the `plot_*` scripts turn those into the
figures. Every run stamps its own provenance (commit, seed, config constants) via
`scripts/provenance.py`.

| Experiment | Script |
|---|---|
| Static retrieval quality | `e33_redesign_eval_script.py` |
| Concept drift | `drift_curve_script.py` → `plot_drift_curve.py` |
| Document churn / deletion | `churn_bitconsensus_script.py` → `plot_churn_curve.py` |
| Memory footprint | `memory_footprint_script.py` |
| Latency and throughput | `speed_benchmark_script.py`, `batch_retrieval_speed_script.py` |
| Maintenance locality | `audit_maintenance_locality.py` → `plot_maintenance_locality.py` |
| Ablation — signature mask | `ablation_mask_script.py`, `ablation_mask_drift_script.py` |
| Ablation — DCDD routing | `ablation_dcdd_script.py`, `ablation_dcdd_drift_script.py` |
| Ablation — ingestion path | `hier_*_script.py`, `ablation_ingestion_router_script.py` |
| Entry-point bottleneck | `audit_entry_competition.py` |
| SNS boundary validation | `validate_noise_subtraction_script.py` |
| FAISS baselines | `faiss_benchmark_script.py`, `churn_faiss_script.py` |

## Layout

```
src/            the index itself — encoder, manager, clusters, and the
                routing / maintenance / retrieval routines
tools/          checkpoint save-load and a structure inspector
scripts/        the experiments behind the reported results, plus the
                shared evaluation harness (eval_common.py)
tests/          unit tests for bit operations and checkpoint round-trips
```

## Status

A single-node, in-memory research prototype in Python — not a production retrieval service. Two
known limitations, both characterized in the evaluation rather than hidden:

- **Ingestion scales with cluster count.** Routing compares every arriving document against every
  base centroid, so per-document latency rises 1.22× over a build. This is deliberate: pruning the
  ingestion path is only safe while the hierarchy is current, and an out-of-date hierarchy
  misplaces documents in a way that compounds.
- **Retrieval quality oscillates between maintenance passes.** Clusters spawned mid-window are not
  yet folded into the hierarchy and compete for the K=3 entry slots. Quality is restored at every
  maintenance pass, with no prolonged downward trend.

## Citation

```bibtex
@mastersthesis{tunwittaya2026bitconsensus,
  title  = {BitConsensus: Semantic Governed Incremental Hyperdimensional Index for Online RAG},
  author = {Tunwittaya, Rattanon},
  school = {Sirindhorn International Institute of Technology, Thammasat University},
  year   = {2026}
}
```

## License

MIT — see [LICENSE](LICENSE).
