import os
import torch
from src.manager import Manager
from src.encoder import HVEncoder
from src.utils.warm_up_func import warm_up_pipeline
from src.utils.live_ingestion import live_ingestion
from src.utils.retriever import retriever

def build_bitconsensus(encoder: object, doc_list: list, warm_up_ratio: float, manager_path) -> object:
    if os.path.exists(manager_path):
        manager = torch.load(manager_path, weights_only = False)

    else:
        manager = Manager()

        num_warm_up_doc = max(1000, int(len(doc_list) * warm_up_ratio))

        packed_doc_hv_matrix = encoder.encode(doc_list, True)
        warm_up_doc_hv_matrix = packed_doc_hv_matrix[: num_warm_up_doc]
        live_doc_hv_matrix = packed_doc_hv_matrix[num_warm_up_doc :]

        warm_up_pipeline(manager, warm_up_doc_hv_matrix)
        live_ingestion(manager, live_doc_hv_matrix)
        torch.save(manager, manager_path)

    bitconsensus_index = manager
    return bitconsensus_index

def search_bitconsensus(encoder: object, query: str|list, bitconsensus_index: object, top_n) -> list:
    if isinstance(query, str):
        query_list = [query]

    else:
        query_list = query

    packed_query_vec_matrix = encoder.encode(query_list, False)
    best_doc_id_per_q_list = []
    result_pair_list = retriever(bitconsensus_index, packed_query_vec_matrix, 3)
    for pair in result_pair_list:
        best_doc_id_list, _ = pair
        best_doc_id_list = best_doc_id_list[ : top_n].tolist()
        best_doc_id_per_q_list.append(best_doc_id_list)

    if isinstance(query, list):
        return best_doc_id_per_q_list
    
    else:
        return best_doc_id_per_q_list[0]




