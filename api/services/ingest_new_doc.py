from src.utils.live_ingestion import live_ingestion
from RAG.bm25.build_bm25 import build_bm25

from api import state

def ingest_new_doc_live(title, description):
    with state.state_lock:     
        doc_content = [title + '\n' + description]
        packed_doc_vec = state.encoder.encode(doc_content, False)
        new_doc_id = live_ingestion(state.bitconsensus_index, packed_doc_vec)
        new_doc_id = new_doc_id[0]

        if new_doc_id == len(state.doc_list):
            state.doc_list.append(doc_content[0])

        elif new_doc_id < len(state.doc_list) and state.doc_list[new_doc_id] == '':
            state.doc_list[new_doc_id] = doc_content[0]

        else:
            raise RuntimeError(f'empty doc list #{new_doc_id} from the total of {len(state.doc_list)} docs mismatched with the index')

        state.bm25_index = build_bm25(state.doc_list)
        state.index_changed = True
        return {'new_doc_id': new_doc_id,
                'live_doc_count': len(state.doc_list) - len(state.bitconsensus_index.free_doc_idx)}