from fastapi import APIRouter, HTTPException, Depends
from api.dependencies import get_state
from api.schemas import GetDocResponse

router = APIRouter()

@router.get('/doc/{doc_id}', response_model = GetDocResponse)
def get_doc_by_id(doc_id: int, app_state = Depends(get_state)):
    if doc_id >= len(app_state.doc_list) or doc_id < 0:
        raise HTTPException(status_code = 404, detail = f'document #{doc_id} not found')

    target_doc = app_state.doc_list[doc_id]

    if target_doc == '':
        raise HTTPException(status_code= 404, detail = f'document #{doc_id} not found')

    else:
        return {'id': doc_id,
            'doc_content': target_doc}