# BitConsensus

**BitConsensus: Semantically Governed Incremental Hyperdimensional Index for Online RAG**

Rattanon Tunwittaya · rattanon.tun@gmail.com

Designed and built as an independent study project for the degree of Master of
Engineering in Artificial Intelligence and Internet of Things at Sirindhorn International
Institute of Technology, Thammasat University.

A binary vector index that reorganizes itself as the corpus changes, so it never has to
be rebuilt from scratch.

Most partition-based indexes train a quantizer once, freeze it, and route everything that
arrives afterward through that fixed partitioning. That works until the data starts
drifting away from whatever the quantizer was trained on. Then documents get assigned to
whichever partition happens to be nearest, placement quality decays, and search quality
goes with it. The usual fix is to periodically throw the index away and rebuild it, which
costs the same whether ten documents changed or ten million.

BitConsensus handles that drift to a degree, without ever rebuilding globally. Some
indexes already repair themselves incrementally - SPFresh splits and merges in place,
Ada-IVF picks partitions to re-cluster by size, centroid movement and access frequency.
But they all decide what to fix from geometry and heuristics. None of them looks at what
the documents inside a partition actually say.

That's the gap this fills. Every cluster keeps a running count of how much its documents
agree, dimension by dimension. From that count it derives a sparse signature of the
dimensions where the agreement is concentrated, and the signature doesn't grow or shrink
with how many documents the cluster holds. A centroid tells you where a cluster is; this
signature tells you what's in it. Routing consults the signature in proportion to how
well established it is, and falls back on plain Hamming distance when it isn't
trustworthy yet. A maintenance pass then runs periodically to repair whatever the
signature says has gone bad - locally, touching only the clusters that need it.

## Try it yourself

Ask your own questions over 30,000 AG News articles through the hybrid RAG pipeline. It
runs on a laptop, CPU only. You need Python and [Ollama](https://ollama.com).

    ollama pull gemma3
    pip install -r requirements.txt
    python dataset/AG_news/ag_news_fetch.py
    mkdir -p RAG/bitconsensus/manager
    python -m RAG.pipeline.ask_hybrid_search

The first run builds the index and saves it, which takes a few minutes; later runs load it
in seconds. Type a question at the prompt and you get an answer plus the three source
articles it came from, or a refusal if the articles don't contain the answer. Type `bye`
to quit. The corpus is news from around 2004, so ask about that era.

To run it on your own documents, or with a different LLM or encoder, see the comments at
the top of `RAG/pipeline/ask_hybrid_search.py`.

## Hardware

Every index evaluation at 100,000 documents ran on an A40, both the GPU and the CPU arms,
because a corpus that size is beyond what a laptop can build in reasonable time.

The RAG pipeline is the exception: index build over 30,000 documents, BM25, and a local
Gemma 3 through Ollama all run on a MacBook Air M1 with 8 GB of RAM, CPU only.

Both models are off the shelf. Gemma 3 runs as Ollama distributes it and MiniLM as
published, with no fine-tuning, no adapters and no retraining for this corpus; the only
thing shaping Gemma's behavior is the prompt.

## Encoding

Documents go through `all-MiniLM-L6-v2` - a small six-layer sentence transformer at 384
dimensions - then through a fixed random projection to 5,120 dimensions, then get
thresholded at zero and packed 64 bits to an int64.

That is where the compactness comes from. The MiniLM output on its own is 384 floats,
which is 1,536 bytes per document - exactly what FAISS Flat stores. After projection and
binarization the same document is 5,120 bits, or 640 bytes. Thirteen times the dimensions
at 42% of the size, because each one costs a bit instead of four bytes.

MiniLM is about 90 MB and runs comfortably on a laptop CPU, and all the retrieval quality
below is built on top of it. FAISS Flat in the tables is operating on the same
384-dimensional MiniLM vectors, so the comparison is on the index, not the embedder.

## Static retrieval quality

CQADupStack, 100,000 documents, 3,864 judged queries. BitConsensus runs under a scan
budget of 5,000 documents per query. Mean over seeds 0, 1, 2.

| Index | Corpus scanned | nDCG@10 | Recall@100 | MRR |
|---|---|---|---|---|
| FAISS Flat (exhaustive ceiling) | 100% | 0.522 | 0.829 | 0.519 |
| FAISS HNSW (float) | graph traversal | 0.520 | 0.825 | 0.517 |
| FAISS HNSW (binary) | graph traversal | 0.515 | 0.820 | 0.513 |
| FAISS IVF, nprobe 16 (library default) | 0.73% | 0.474 | 0.725 | 0.477 |
| FAISS IVF, nprobe 128 (~5% of corpus) | 5.34% | 0.512 | 0.803 | 0.510 |
| BitConsensus | 5.14% | 0.490 | 0.768 | 0.492 |

FAISS Flat is in the table as a reference, not a competitor. It compares every query
against every document, so nothing is pruned, and its score is the best retrieval quality
this embedding can produce on the corpus - in this table and in the drift table below. Every
approximate index is spending quality to buy a cheaper search, and Flat sets the price.

Two IVF rows, because nprobe is not a scan budget. At its library default IVF reads 0.73%
of the corpus, so putting that row next to BitConsensus at 5% compares effort, not
quality. Give IVF the same 5% and it wins - and it already matches 0.490 while reading
1.41%. On a static corpus at equal scan depth, a well-tuned offline IVF is the better
index. The argument for BitConsensus is what happens once the corpus stops being static.

## Retrieval quality under concept drift

Three CQADupStack subforums streamed in order - android, then english, then gaming -
insert-only, no rebuilds. The IVF quantizer trains once on android and stays frozen,
which is the condition being tested. Final checkpoint, 108,520 documents.

| Index | Corpus scanned | android (trained on) | english (unseen) | gaming (unseen) |
|---|---|---|---|---|
| FAISS Flat (exact) | 100% | 0.532 | 0.476 | 0.564 |
| BitConsensus | 4.61% | 0.519 | 0.440 | 0.513 |
| FAISS IVF, nprobe 16 | 4.83% | 0.516 | 0.364 | 0.409 |

At the same ~5% scan depth, the gap to exact search on the newest domain is 0.051 for
BitConsensus against 0.154 for the frozen quantizer. Look at the android column: on the
domain the quantizer was actually trained on, the two are level. The separation only shows
up on domains it never saw, and it widens with arrival order. The frozen IVF can close that
gap by scanning harder, but it needs nprobe 96 to do it - 20.3% of the corpus, about four
times the budget.

## Document churn and maintenance

Over 400,000 insertions and deletions, a 10x turnover of the corpus, the live-set
footprint stays flat at 26 MB with zero dead slots. Tombstoning would have reached around
282 MB. One maintenance pass brings a decayed index back to parity with a fresh rebuild,
0.579 against 0.578 nDCG@10.

The repairs stay local. Across a twelve-cycle build, maintenance re-routed 649 ± 63
documents in total. A single global rebuild would have re-placed all 100,000.

## Memory

One advantage of working in binary is that the index stays compact. Documents are stored
as packed binary hypervectors rather than floating-point vectors, and clusters are tracked
by relationship rather than by neighbor links, so there is less to keep per document than
a graph index needs. Resident size of a fully built index at 100,000 documents:

| Index | Total | Per doc |
|---|---|---|
| BitConsensus (live set) | 82.5 MB | 825 B |
| FAISS Binary HNSW | 91.2 MB | 912 B |
| BitConsensus (incl. pre-allocated buffer) | 149.9 MB | 1,499 B |
| FAISS Flat | 153.6 MB | 1,536 B |
| FAISS IVF | 158.3 MB | 1,583 B |
| FAISS HNSW (float) | 180.8 MB | 1,808 B |

At the same 100,000-document mark, excluding the pre-allocated buffer, BitConsensus is
9.5% smaller than Binary HNSW, 47.9% smaller than IVF and 54.4% smaller than float HNSW.
It holds about 94% of float HNSW's retrieval quality on 45.6% of its memory.

77.6% of what it uses is the packed document vectors themselves, which is irreducible and
scales with the corpus. Everything structural scales with cluster count, not document
count.

## Speed

Raw speed is not a contribution here. This is an unoptimized pure-Python research
prototype, and FAISS - a mature C++ library with SIMD kernels - is far faster at
everything. These numbers are here to show the architecture is workable and where the
implementation bottleneck sits, not to compete.

| Operation | CPU | GPU | Speedup | Throughput CPU / GPU |
|---|---|---|---|---|
| Query | 4.44 ms (P99 5.24) | 1.79 ms (P99 1.92) | 2.5x | 225 / 557 q/s |
| Document ingestion | 21.33 ms (P99 29.45) | 8.48 ms (P99 10.10) | 2.5x | 47 / 118 docs/s |
| Maintenance cycle | 173.66 s | 3.25 s | 53x | - |
| Full 100k build | 59.9 min | 9.5 min | 6.3x | - |
| Maintenance as share of stream time | 62% | 7% | - | - |

The 53x on maintenance against 2.5x on query and ingestion is the gap worth explaining.
The maintenance cycle is completely vectorized, so the GPU has something to work with.
Query and ingestion are measured one document and one query at a time, because that is
the workload this index is built for - an online stream where items arrive individually,
not a batch job. Measuring them that way is deliberate, but it also means each one spends
most of its time in a Python loop rather than in a tensor operation.

In an actual deployment you would batch, and that recovers a good part of it. On GPU, a
batch of 8 gets 1.59 ms/query and 629 q/s, 48% better than one at a time. Past that the
returns stop: going from 8 to 128 adds about 5%, because the scan-budget fill step inside
the retriever is still an unvectorized loop costing a fixed 0.73 ms no matter the batch
size. Vectorizing that step is the single highest-value optimization left.

So: deployable on CPU at small scale, GPU-amenable above that, batch size 8 as the
practical default, and the periodic reorganization is the part that benefits most from a
GPU.

## RAG pipeline

`RAG/` puts the index behind a working hybrid search pipeline over 30,000 AG News
articles. BitConsensus provides the semantic search and BM25 provides the exact lexical
search; reciprocal rank fusion merges the two ranked lists, and the top 3 become context
for a local Gemma 3 through Ollama.

The eval set (`dataset/AG_news/eval_set.jsonl`) is 200 questions: 150 answerable, and 50
deliberately not. Keeping those apart matters, because refusing to answer something you
should have answered is a different failure from making something up about a question
with no answer in the corpus. The first 31 questions were written by hand; the other 169
were generated with AI assistance, and every one was checked against the corpus - each
answerable question lists only the articles that actually state its answer, and each
unanswerable one was keyword-searched to confirm no article answers it. The unanswerable
set mixes events after the corpus period, general how-to questions, and near misses where
the corpus covers a closely related story but not the answer.

| | |
|---|---|
| Relevant article retrieved in the top 3 (answerable) | 143 / 150 (95%) |
| Relevant article ranked first | 123 / 150 (82%) |
| Recall@3 | 0.809 |
| Correct refusal on unanswerable questions | 47 / 50 (94%) |
| False refusal on answerable questions | 4 / 150 |
| No refusal on unanswerable questions | 3 / 50 |

All four false refusals happened on questions where retrieval missed, so with no relevant
article in the context, refusing was the right call. Of the three unanswerable questions
that weren't refused, one is a real hallucination: asked about the 2007 World Series, the
model retrieved the 2004 Red Sox sweep and relabeled it 2007. The other two invented
nothing but answered in their own words instead of the refusal sentence. Whether the
answers to answerable questions are correct isn't scored yet; the numbers above measure
retrieval and refusal behavior only. The full run, with every question, response and
source list, is in `RAG/cached_response/hybrid_search_0.2_warm_up_response.jsonl`.

Earlier runs under `RAG/bitconsensus/AG_news/` used the original 31 questions, which can't
separate retrieval configurations from each other, so no comparison is drawn from them.

## API

`api/` wraps the same pipeline in a FastAPI service, so the index can be searched, queried
and changed over HTTP while it runs. Documents are added and deleted live through the
index's own ingestion and deletion paths, with no index rebuild. After the first four
commands in [Try it yourself](#try-it-yourself):

    mkdir -p api/manager api/corpus
    uvicorn api.main:app

Then open http://127.0.0.1:8000/docs to try every endpoint from the browser. If the index
isn't built yet, the first start builds it.

| Method | Path | What it does |
|---|---|---|
| GET | `/ask?question=...` | hybrid search, then an answer generated from the top 3 articles |
| GET | `/bc_search?question=...` | the same, with BitConsensus semantic search only |
| GET | `/exact_search?question=...` | the same, with BM25 only |
| GET | `/doc/{id}` | the text of one document |
| GET | `/index_size` | the number of live documents |
| POST | `/ingest` | add a document, body `{"title": "...", "description": "..."}`; returns its id |
| DELETE | `/doc/{id}` | delete a document |

Each search endpoint returns the answer with its ranked source articles, so the three
retrieval methods can be compared on the same question. The model, prompt and candidate
counts are set in `api/config.py`.

Changes are saved on a clean shutdown (Ctrl+C): the index and the full document list go to
`api/manager/` and `api/corpus/`, and the next start loads them instead of the original
corpus, which is never modified. On startup the server checks that the saved index and
document list agree - same length, same deleted ids - and refuses to start if they don't.
Delete the two saved files to go back to the original corpus.

Things to know:

- Deleted ids are reused, so an id identifies a document only until it's deleted.
- All state lives in memory in one process, so run a single worker. A lock makes searches,
  ingestion and deletion take turns; answer generation runs outside it, on a copy of the
  retrieved articles.
- Every ingest and delete rebuilds the BM25 index from scratch, which is quick at 30,000
  documents but grows with the corpus.
- If the process is killed instead of shut down, changes since the last start are lost.
- There's no authentication; it's meant to run locally.

## Limitations, and what would fix them

**Ingestion latency scaling.** Routing a new document compares it against every base
centroid, so latency grows as the structure does - the last 10% of documents ingest at
1.22x the latency of the first 10%. Two fixes work together: micro-batching to amortize
GPU launch overhead per routing trip, and pruning the ingestion path so it doesn't walk
every centroid. Pruning is only safe while the hierarchy is current, which needs the
adaptive trigger below.

**Entry point crowding.** The retriever opens the three clusters nearest the query. As
super-less clusters accumulate they compete for those three slots and can push the
supercluster holding the relevant documents off the list. An adaptive trigger that
re-derives the hierarchy as soon as a super-less cluster appears folds them back in and
removes the crowding.

**Quality dips between maintenance passes.** Quality is only guaranteed at
post-maintenance checkpoints. Over the churn stream, nDCG@10 measured just before each
cycle swings between 0.281 and 0.580, while every post-maintenance reading comes back to
0.59-0.61 with no downward trend. Same cause, same fix: it's the super-less clusters
accumulating since the last cycle, and the adaptive trigger handles it.

That one trigger fixes all three. Its cost scales with structure size and with how often
the workload spawns super-less clusters, which varies a lot - the churn stream produced
seventeen outstanding after only four thousand insertions, while the drift stream spawned
0.43 per thousand documents. So the threshold has to be tunable, not a constant.

**Secondary assignment global recomputation.** Secondary assignment rescores every live
document against every base centroid, and it's 77% of a cycle's time - growing from 1.35 s
at 45,000 documents to 4.20 s at 100,000, which is 3.11x the cost for 2.22x the corpus.
Only 22.8% of centroids actually move during a steady-state window, so scoping the
recompute to documents in displaced clusters would skip most of the work. Caching the
packed centroid matrix between cycles costs 0.64 MB at this scale. The risk is stale or
missing secondaries, which would show up as a rise in self-miss.

**One dataset family, one scale.** Everything here runs on three CQADupStack subforums,
so it characterizes community question-answering and not much else. Specialized corpora -
medical, code - have different pairwise distance distributions, which would change the
derived constants and the mask density. And at a corpus scale of 10^5, scalability claims
are unverified. More BEIR collections would address both at once: MS MARCO extends scale
by two orders of magnitude, while TREC-COVID, FiQA and ArguAna vary vocabulary density
and topical separation.

**Memory is a conservative upper bound.** Peak allocation during supercluster derivation
and secondary reassignment runs several times the resident footprint. Capping intermediate
allocations would bound that, and bit-packing the mask matrix, which currently spends a
full byte per dimension, would shrink that component eightfold for about 4% off the total.
Neither needs an architectural change.

## Layout

    src/                the index: encoder, manager, clusters, routing, maintenance, retrieval
    scripts/            the experiments behind every number above
    scripts/ablations/  per-mechanism ablations from the dissertation
    RAG/                hybrid search, prompt augmentation, generation, eval harness
    api/                FastAPI service: search, answers, live ingestion and deletion
    tools/              checkpoint and state inspection
    tests/              bit operations and checkpoint round-trip

Everything under `src/` is written by hand - the encoder, the cluster structures, the
health telemetry, the DCDD routing function, the maintenance cycle, the retriever and the
deletion path. No generated code and no implementation lifted from elsewhere. The design
and every line of it are mine.

## Running it

    pip install -r requirements.txt
    python -m scripts.check_env

To rerun the RAG evaluation over the full question set, run the first four commands in
[Try it yourself](#try-it-yourself), then:

    python -m RAG.pipeline.hybrid_search_pipeline_eval

---

The claim underneath all of this is that retrieval quality in a partition-based index
depends mostly on where documents get put, not on how cleverly you search afterward - and
that placement can be kept correct without ever rebuilding globally. The observation that
made it measurable doesn't depend on this particular architecture: placement effects are
invisible in a static snapshot taken after a maintenance pass, and only show up inside
the ingestion window. A streaming index measured at rest won't tell you what it does
under load.
