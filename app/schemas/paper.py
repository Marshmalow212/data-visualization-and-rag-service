from datetime import datetime

from pydantic import BaseModel


class PaperOut(BaseModel):
    arxiv_id: str
    title: str
    authors: list[str]
    primary_category: str | None
    categories: list[str]
    published_date: datetime
    updated_date: datetime
    doi: str | None
    journal_ref: str | None

    model_config = {"from_attributes": True}
