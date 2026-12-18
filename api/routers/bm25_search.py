from fastapi import APIRouter
from api.services.search import exact_search_with_response

router = APIRouter()

@router.get('/exact_search')
def bm25_search(question: str):
    response = exact_search_with_response(question)
    return response