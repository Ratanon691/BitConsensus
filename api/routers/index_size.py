from fastapi import APIRouter
from api import state

router = APIRouter()

@router.get('/index_size')
def live_doc_count():
    with state.state_lock:
        return {'live_doc' :len(state.doc_list) - len(state.bitconsensus_index.free_doc_idx)}