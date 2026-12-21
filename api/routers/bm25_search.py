from fastapi import APIRouter, Depends
from api.services.search import exact_search_with_response
from api.schemas import SearchResponse
from api.dependencies import get_state

router = APIRouter()

@router.get('/exact_search', response_model = SearchResponse)
def bm25_search(question: str, app_state = Depends(get_state)):
    response = exact_search_with_response(app_state, question)
    return response