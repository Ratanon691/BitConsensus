import logging
logger = logging.getLogger(__name__)

from RAG.bitconsensus.bc_function import search_bitconsensus
from RAG.bm25.build_bm25 import search_bm25
from RAG.hybrid_search.hybrid_search_func import hybrid_search
from RAG.prompt_augmentation.query_prep import augmented_generation_pipeline
from api.config import final_top_n, n_candidate, model_instruction, model, temperature

def build_response(question, retrieved_doc_id_list,cached_retrieved_doc_content):
    question_list = [question]
    cached_response, source_doc_id_whole = augmented_generation_pipeline([retrieved_doc_id_list], cached_retrieved_doc_content, question_list, model, model_instruction, temperature)
    result = []
    for pos, doc_id in enumerate(source_doc_id_whole[0], start = 1):
        doc_content = cached_retrieved_doc_content[doc_id]
        result.append({'rank': pos,
                       'source_id': doc_id,
                       'source_context': doc_content})
    response = {'question': question,
                'response': cached_response[0],
                'source': result}
    return response

#must call inside state_lock
def caching_context(app_state, retrieved_doc_id_list):
    final_retrieved_doc_id = []
    cached_retrieved_doc_content = {}
    for retrieved_id in retrieved_doc_id_list:
        if app_state.doc_list[retrieved_id] != '':
            final_retrieved_doc_id.append(retrieved_id)
            cached_retrieved_doc_content[retrieved_id] = app_state.doc_list[retrieved_id]
    return cached_retrieved_doc_content, final_retrieved_doc_id

def semantic_search_with_response(app_state, question: str):
    with app_state.state_lock:
        retrieved_doc_id_list = search_bitconsensus(app_state.encoder, question, app_state.bitconsensus_index, final_top_n)
        cached_retrieved_doc_content, final_retrieved_doc_id = caching_context(app_state, retrieved_doc_id_list)
        logger.debug(f'Question: {question}, Retrieved doc id: {final_retrieved_doc_id}')
    response = build_response(question, final_retrieved_doc_id,cached_retrieved_doc_content)
    return response

def exact_search_with_response(app_state, question: str):
    with app_state.state_lock:
        retrieved_doc_id_list = search_bm25(app_state.bm25_index, question, final_top_n)
        cached_retrieved_doc_content, final_retrieved_doc_id = caching_context(app_state, retrieved_doc_id_list)
        logger.debug(f'Question: {question}, Retrieved doc id: {final_retrieved_doc_id}')
    response = build_response(question, final_retrieved_doc_id,cached_retrieved_doc_content)

    return response

def hybrid_search_with_response(app_state, question: str):
    with app_state.state_lock:
        retrieved_doc_id_list = hybrid_search(app_state.bitconsensus_index, app_state.encoder, app_state.bm25_index, question, n_candidate, final_top_n)
        cached_retrieved_doc_content, final_retrieved_doc_id = caching_context(app_state, retrieved_doc_id_list)
        logger.debug(f'Question: {question}, Retrieved doc id: {final_retrieved_doc_id}')
    response = build_response(question, final_retrieved_doc_id,cached_retrieved_doc_content)
    return response