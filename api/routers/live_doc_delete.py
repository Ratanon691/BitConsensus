from fastapi import APIRouter, HTTPException

from api.services.delete import delete_doc_live

router = APIRouter()

@router.delete('/doc/{doc_id}')
def live_doc_deletion(doc_id: int):
    try:
        complete = delete_doc_live(doc_id)
        return complete
    except ValueError as e:
        raise HTTPException(status_code = 404, detail= str(e))
