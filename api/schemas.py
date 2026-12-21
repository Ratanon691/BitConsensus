from pydantic import BaseModel

class NewDoc(BaseModel):
    title: str
    description: str

class DeletedResponse(BaseModel):
    deleted_doc_id: int
    deleted_from_cluster_id: int
    current_index_size: int

class IngestedResponse(BaseModel):
    new_doc_id: int
    live_doc_count: int

class SourceDoc(BaseModel):
    rank:int
    source_id: int
    source_context: str

class SearchResponse(BaseModel):
    question: str
    response: str
    source: list[SourceDoc]

class IndexSize(BaseModel):
    live_doc: int

class GetDocResponse(BaseModel):
    id: int
    doc_content: str

