import json
import os
import numpy as np
from rank_bm25 import BM25Okapi

document_path = 'dataset/AG_news/corpus.jsonl'
cached_doc_list_path = 'dataset/AG_news/cached_doc_list.json'

def tokenizer(doc):
    if isinstance(doc,list):
        tokenized_string_list = []
        for string in doc:
            tokenized_string = string.lower().split()
            tokenized_string_list.append(tokenized_string)
        return tokenized_string_list
    else:
        tokenized_string = doc.lower().split()
        return tokenized_string

def build_bm25(doc_list):
    tokenized_doc_list = tokenizer(doc_list)
    bm25_index = BM25Okapi(tokenized_doc_list)
    return bm25_index

def search_bm25(bm25_index, query, top_n):
    if isinstance(query, str):
        query_list = [query]

    else:
        query_list = query

    best_doc_id_list_per_q = []
    for q in query_list:
        tokenized_query = tokenizer(q)
        score_array = bm25_index.get_scores(tokenized_query)
        best_doc_id_array = np.argsort(score_array)[::-1][: top_n]
        best_doc_id_list_per_q.append(best_doc_id_array.tolist())
    if isinstance(query, list):
        return best_doc_id_list_per_q

    else:
        return best_doc_id_list_per_q[0]

if __name__ == '__main__':

    if os.path.exists(cached_doc_list_path):
        with open(cached_doc_list_path, mode = 'r') as f:
            doc_list = json.load(f)

    else:
        doc_list = []
        with open(document_path, mode = 'r') as d:
            for line in d:
                doc = json.loads(line)
                doc_text = (doc['title'] + '\n' + doc['description'])
                doc_list.append(doc_text)

        with open(cached_doc_list_path, mode = 'w') as f:
            json.dump(doc_list, f)    

    bm25_index = build_bm25(doc_list)
    question = 'Which country took gold and silver in the men\'s Olympic triathlon in Athens?'
    retrieved_doc_id_list = search_bm25(bm25_index, question, 3)
    print(f'{retrieved_doc_id_list}')