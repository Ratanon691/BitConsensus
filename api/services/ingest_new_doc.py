import logging
logger = logging.getLogger(__name__)

from src.utils.live_ingestion import live_ingestion
from RAG.bm25.build_bm25 import build_bm25


def ingest_new_doc_live(app_state, title, description):
    with app_state.state_lock:     
        doc_content = [title + '\n' + description]
        packed_doc_vec = app_state.encoder.encode(doc_content, False)
        new_doc_id = live_ingestion(app_state.bitconsensus_index, packed_doc_vec)
        new_doc_id = new_doc_id[0]

        if new_doc_id == len(app_state.doc_list):
            app_state.doc_list.append(doc_content[0])
            logger.info(f'Ingested a new doc with a new id# {new_doc_id}')

        elif new_doc_id < len(app_state.doc_list) and app_state.doc_list[new_doc_id] == '':
            app_state.doc_list[new_doc_id] = doc_content[0]
            logger.info(f'Ingested a new doc with reused id# {new_doc_id}')

        else:
            logger.error(f'Doc_list and index\'s document mismatched at ID {new_doc_id}')
            raise RuntimeError(f'empty doc list #{new_doc_id} from the total of {len(app_state.doc_list)} docs mismatched with the index')

        app_state.bm25_index = build_bm25(app_state.doc_list)
        app_state.index_changed = True
        return {'new_doc_id': new_doc_id,
                'live_doc_count': len(app_state.doc_list) - len(app_state.bitconsensus_index.free_doc_idx)}