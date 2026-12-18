from pydantic import BaseModel

class NewDoc(BaseModel):
    title: str
    description: str