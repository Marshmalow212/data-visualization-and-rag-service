from pydantic import BaseModel


class CategoryOverTimePoint(BaseModel):
    period: str
    category: str
    paper_count: int


class TopCategory(BaseModel):
    category: str
    paper_count: int


class TopAuthor(BaseModel):
    author: str
    paper_count: int
