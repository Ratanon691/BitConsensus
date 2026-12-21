import json
import os
import threading
import logging

from api.config import *

from src.encoder import HVEncoder
from RAG.bitconsensus.bc_function import build_bitconsensus
from RAG.bm25.build_bm25 import build_bm25

logger = logging.getLogger(__name__)


class RAGState:
    def __init__(self):
        self.doc_list = []
        self.index_changed = False
        self.encoder = HVEncoder()

        if os.path.exists(saved_manager_path) and os.path.exists(saved_corpus_path):
            manager_path = saved_manager_path
            logger.info('Loading saved index')
            with open(saved_corpus_path, mode = 'r') as nc:
                for line in nc:
                    self.doc_list.append(json.loads(line))   
        else:
            manager_path = initial_manager_path

            logger.info('Loading a new corpus')
            with open(corpus_path, mode = 'r') as c:
                for line in c:
                    doc = json.loads(line)
                    doc_text = (doc['title'] + '\n' + doc['description'])
                    self.doc_list.append(doc_text) 

        self.bitconsensus_index = build_bitconsensus(self.encoder, self.doc_list, 0.2, manager_path)
        if self.bitconsensus_index.global_doc_count != len(self.doc_list):
            raise RuntimeError(f'Document list and index mismatched: Live doc in index -> {self.bitconsensus_index.global_doc_count}, Doc_list -> {len(self.doc_list)}')

        empty_id_set = set()
        for doc_pos, doc_exist in enumerate(self.doc_list):
            if doc_exist == '':
                empty_id_set.add(doc_pos)

        if empty_id_set != self.bitconsensus_index.free_doc_idx:
            raise RuntimeError(f'Empty doc set mismatch: empty text -> {empty_id_set}, empty id in index {self.bitconsensus_index.free_doc_idx}')

        logger.info(f'Corpus loaded successfully: ({len(self.doc_list)} docs) with id# {empty_id_set} empty')

        self.bm25_index = build_bm25(self.doc_list)
        
        self.state_lock = threading.Lock()