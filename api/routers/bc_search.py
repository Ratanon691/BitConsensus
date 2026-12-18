from fastapi import APIRouter
from api.services.search import semantic_search_with_response

router = APIRouter()

@router.get('/bc_search')
def bc_search(question: str):
    response = semantic_search_with_response(question)
    return response
