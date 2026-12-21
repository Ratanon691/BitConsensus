from fastapi import APIRouter, Depends
from api.services.search import semantic_search_with_response
from api.schemas import SearchResponse
from api.dependencies import get_state

router = APIRouter()

@router.get('/bc_search', response_model = SearchResponse)
def bc_search(question: str, app_state = Depends(get_state)):
    response = semantic_search_with_response(app_state, question)
    return response
