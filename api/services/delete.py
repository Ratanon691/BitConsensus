import logging
logger = logging.getLogger(__name__)

from src.utils.delete_doc import delete_doc
from RAG.bm25.build_bm25 import build_bm25

def delete_doc_live(app_state, doc_id:int):
    with app_state.state_lock:    
        if doc_id >= len(app_state.doc_list) or doc_id < 0:
                logger.warning(f'ID {doc_id} is out of bound')
                raise ValueError(f'Doc# {doc_id} not found')
        
        target_doc = app_state.doc_list[doc_id]

        if target_doc == '':
                logger.warning(f'ID {doc_id} is empty')
                raise ValueError(f'Doc# {doc_id} not found')

        else:   
                target_cluster_id = delete_doc(app_state.bitconsensus_index, doc_id)
                app_state.doc_list[doc_id] = ''
                app_state.bm25_index = build_bm25(app_state.doc_list)
                app_state.index_changed = True
                logger.info(f'Doc# {doc_id} is deleted from cluster# {target_cluster_id}, ID is empty')

        return {'deleted_doc_id': doc_id,
                'deleted_from_cluster_id': target_cluster_id,
                'current_index_size': len(app_state.doc_list) - len(app_state.bitconsensus_index.free_doc_idx)}
