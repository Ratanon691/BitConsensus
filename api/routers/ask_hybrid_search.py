from fastapi import APIRouter
from api.services.search import hybrid_search_with_response

router = APIRouter()

@router.get('/ask')
def ask_hybrid_search(question: str):
    response = hybrid_search_with_response(question)
    return response