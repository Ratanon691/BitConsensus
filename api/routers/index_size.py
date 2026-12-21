from fastapi import APIRouter, Depends
from api.dependencies import get_state
from api.schemas import IndexSize

router = APIRouter()

@router.get('/index_size', response_model = IndexSize)
def live_doc_count(app_state = Depends(get_state)):
    with app_state.state_lock:
        return {'live_doc' :len(app_state.doc_list) - len(app_state.bitconsensus_index.free_doc_idx)}