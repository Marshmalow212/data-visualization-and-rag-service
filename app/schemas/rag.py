from pydantic import BaseModel


class AskRequest(BaseModel):
    question: str


class AskSource(BaseModel):
    arxiv_id: str
    title: str
    score: float
    authors: str = ""
    primary_category: str = ""
    doi: str = ""
    link: str = ""
    journal_ref: str = ""


class AskResponse(BaseModel):
    answer: str
    sources: list[AskSource]
