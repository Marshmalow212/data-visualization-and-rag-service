from pydantic import BaseModel, Field


class IngestRequest(BaseModel):
    categories: list[str] = Field(default_factory=lambda: ["cs.AI"])
    max_results: int = Field(default=100, ge=1, le=2000)
    start: int = Field(default=0, ge=0)
    total: int = Field(default=1000, ge=1, description="Total papers to pull across pages")


class IngestResponse(BaseModel):
    job_status: str
    detail: str
