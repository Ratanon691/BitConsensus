import json
import os
import threading

from api.config import *

from src.encoder import HVEncoder
from RAG.bitconsensus.bc_function import build_bitconsensus
from RAG.bm25.build_bm25 import build_bm25

doc_list = []
index_changed = False

if os.path.exists(saved_manager_path) and os.path.exists(saved_corpus_path):
    manager_path = saved_manager_path
    with open(saved_corpus_path, mode = 'r') as nc:
        for line in nc:
            doc_list.append(json.loads(line))   
else:
    manager_path = initial_manager_path

    with open(corpus_path, mode = 'r') as c:
        for line in c:
            doc = json.loads(line)
            doc_text = (doc['title'] + '\n' + doc['description'])
            doc_list.append(doc_text)         

encoder = HVEncoder()
bitconsensus_index = build_bitconsensus(encoder, doc_list, 0.2, manager_path)

if bitconsensus_index.global_doc_count != len(doc_list):
    raise RuntimeError(f'Document list and index mismatched: Live doc in index -> {bitconsensus_index.global_doc_count}, Doc_list -> {len(doc_list)}')

empty_id_set = set()
for doc_pos, doc_exist in enumerate(doc_list):
    if doc_exist == '':
        empty_id_set.add(doc_pos)

if empty_id_set != bitconsensus_index.free_doc_idx:
    raise RuntimeError(f'Empty doc set mismatch: empty text -> {empty_id_set}, empty id in index {bitconsensus_index.free_doc_idx}')


bm25_index = build_bm25(doc_list)

state_lock = threading.Lock()