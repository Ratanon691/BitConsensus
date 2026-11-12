"""Generic BEIR loader + corpus sampler (dataset-agnostic; mirrors load_scifact's signature).

Any BEIR dataset in the standard layout drops in:
    dataset/<name>/corpus.jsonl        {"_id","title","text"}
    dataset/<name>/queries.jsonl       {"_id","text"}
    dataset/<name>/qrels/<split>.tsv   query-id  corpus-id  score   (with header row)

    load_beir("dataset/quora")  ->  (corpus_ids, corpus_texts, query_ids, query_texts, qrels)

`sample_corpus` makes a laptop-sized subset that stays a VALID retrieval task: it keeps every
document referenced by the evaluated qrels, then fills up to N with random other docs — so
recall is not silently broken by sampling.
"""
import json
import random


def load_beir(data_dir, split="test"):
    corpus_ids, corpus_texts = [], []
    with open(f"{data_dir}/corpus.jsonl") as f:
        for line in f:
            r = json.loads(line)
            corpus_ids.append(r["_id"])
            corpus_texts.append((r.get("title", "") + " " + r.get("text", "")).strip())

    qrels = {}
    with open(f"{data_dir}/qrels/{split}.tsv") as f:
        next(f)  # header
        for line in f:
            qid, did, score = line.strip().split("\t")
            qrels.setdefault(qid, {})[did] = int(score)

    query_ids, query_texts = [], []
    with open(f"{data_dir}/queries.jsonl") as f:
        for line in f:
            r = json.loads(line)
            if r["_id"] in qrels:            # only the judged split
                query_ids.append(r["_id"])
                query_texts.append(r["text"])
    return corpus_ids, corpus_texts, query_ids, query_texts, qrels


def sample_corpus(corpus_ids, corpus_texts, qrels, n, seed=42):
    """Subset of ~n docs that keeps every qrel-relevant doc (valid recall). Order is stable."""
    id_to_text = dict(zip(corpus_ids, corpus_texts))
    must_keep = {did for rels in qrels.values() for did, s in rels.items() if s > 0 and did in id_to_text}
    if len(must_keep) >= n:
        print(f"  note: {len(must_keep)} relevant docs >= sample n={n}; using all relevant docs only.")
        keep = list(must_keep)
    else:
        others = [d for d in corpus_ids if d not in must_keep]
        random.Random(seed).shuffle(others)
        keep = list(must_keep) + others[: n - len(must_keep)]
    keep_set = set(keep)
    # preserve original corpus order among the kept ids (deterministic)
    sampled_ids = [d for d in corpus_ids if d in keep_set]
    sampled_texts = [id_to_text[d] for d in sampled_ids]
    return sampled_ids, sampled_texts
