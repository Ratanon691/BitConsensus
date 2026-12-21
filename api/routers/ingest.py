from fastapi import APIRouter, Depends
from api.schemas import NewDoc, IngestedResponse
from api.services.ingest_new_doc import ingest_new_doc_live
from api.dependencies import get_state

router = APIRouter()

@router.post('/ingest', response_model = IngestedResponse)
def ingest_new_doc(new_doc: NewDoc, app_state = Depends(get_state)):
    completed = ingest_new_doc_live(app_state, new_doc.title, new_doc.description)
    return completed