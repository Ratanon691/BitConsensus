from RAG.bitconsensus.bc_function import search_bitconsensus
from RAG.bm25.build_bm25 import search_bm25
from RAG.hybrid_search.fusion_func import reciprocal_rank_fusion

def hybrid_search(bitconsensus_index: object, encoder: object, bm25_index: object, query: str | list, n_candidate: int, final_top_n: int) -> list:
    if isinstance(query,str):
        query_list = [query]
    else:
        query_list = query
    
    bc_ranked_doc_id_list = search_bitconsensus(encoder, query_list, bitconsensus_index, n_candidate)
    bm_ranked_doc_id_list = search_bm25(bm25_index, query_list, n_candidate)

    final_best_doc_id_list_per_q = []
    for bc_list, bm_list in zip(bc_ranked_doc_id_list, bm_ranked_doc_id_list):
        final_best_doc_id_list = reciprocal_rank_fusion(bc_list, bm_list, final_top_n)
        final_best_doc_id_list_per_q.append(final_best_doc_id_list)

    if isinstance(query, list):
        return final_best_doc_id_list_per_q
    
    else:
        return final_best_doc_id_list_per_q[0]


