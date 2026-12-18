from fastapi import APIRouter
from api.schemas import NewDoc
from api.services.ingest_new_doc import ingest_new_doc_live
router = APIRouter()

@router.post('/ingest')
def ingest_new_doc(new_doc: NewDoc):
    completed = ingest_new_doc_live(new_doc.title, new_doc.description)
    return completed