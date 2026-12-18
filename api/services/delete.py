from src.utils.delete_doc import delete_doc
from RAG.bm25.build_bm25 import build_bm25
from api import state

def delete_doc_live(doc_id:int):
    with state.state_lock:    
        if doc_id >= len(state.doc_list) or doc_id < 0:
                raise ValueError(f"doc # {doc_id} was not found")
        target_doc = state.doc_list[doc_id]

        if target_doc == '':
                raise ValueError(f"doc # {doc_id} was not found")

        else:   
                target_cluster_id = delete_doc(state.bitconsensus_index, doc_id)
                state.doc_list[doc_id] = ''
                state.bm25_index = build_bm25(state.doc_list)
                state.index_changed = True
        return {'deleted_doc_id': doc_id,
                'deleted_from_cluster_id': target_cluster_id,
                'current_index_size': len(state.doc_list) - len(state.bitconsensus_index.free_doc_idx)}
