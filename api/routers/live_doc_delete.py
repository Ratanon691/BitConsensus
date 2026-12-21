from fastapi import APIRouter, HTTPException, Depends

from api.services.delete import delete_doc_live
from api.schemas import DeletedResponse
from api.dependencies import get_state


router = APIRouter()

@router.delete('/doc/{doc_id}', response_model= DeletedResponse)
def live_doc_deletion(doc_id: int, app_state = Depends(get_state)):
    try:
        complete = delete_doc_live(app_state, doc_id)
        return complete
    except ValueError as e:
        raise HTTPException(status_code = 404, detail= str(e))
