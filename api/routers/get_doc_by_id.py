from fastapi import APIRouter, HTTPException
from api import state

router = APIRouter()

@router.get('/doc/{doc_id}')
def get_doc_by_id(doc_id: int):
    if doc_id >= len(state.doc_list) or doc_id < 0:
        raise HTTPException(status_code = 404, detail = f'document #{doc_id} does not exist')

    target_doc = state.doc_list[doc_id]

    if target_doc == '':
        raise HTTPException(status_code= 404, detail = f'document #{doc_id} does not exist')

    else:
        return {'id': doc_id,
            'doc_content': target_doc}