def reciprocal_rank_fusion(bitconsensus_retrieved_doc_list, bm_retrieved_doc_list, top_n = 3):
    doc_fused_score = {}

    for i, doc_id in enumerate(bitconsensus_retrieved_doc_list):
        rank = i + 1
        doc_fused_score[doc_id] = 1 / (60 + rank)

    for d, doc_id in enumerate(bm_retrieved_doc_list):
        rank = d + 1
        doc_fused_score[doc_id] = doc_fused_score.get(doc_id, 0) + 1 / (60 + rank)

    top_n_id = sorted(doc_fused_score, key = doc_fused_score.get, reverse = True)[: top_n]
    return top_n_id