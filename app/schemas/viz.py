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


class StatsResponse(BaseModel):
    papers_by_category_over_time: list[CategoryOverTimePoint]
    top_categories: list[TopCategory]
    top_authors: list[TopAuthor]
