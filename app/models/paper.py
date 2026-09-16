from datetime import datetime
from enum import IntEnum

from pgvector.sqlalchemy import Vector
from sqlalchemy import JSON, Column, DateTime, ForeignKey, Integer, String, Table, Text, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

# JSONB on Postgres (indexable, native jsonb type); generic JSON elsewhere so
# tests can run against sqlite without a live Postgres.
JsonVariant = JSON().with_variant(JSONB(), "postgresql")

from app.config import get_settings
from app.core.db.base import Base

settings = get_settings()

class TrainedStatus(IntEnum):
    """Whether a paper's row is reflected in the vector store yet."""

    PENDING = 0
    DONE = 1


paper_authors = Table(
    "paper_authors",
    Base.metadata,
    Column("paper_id", ForeignKey("papers.id", ondelete="CASCADE"), primary_key=True),
    Column("author_id", ForeignKey("authors.id", ondelete="CASCADE"), primary_key=True),
    Column("position", Integer, nullable=False, default=0),
)

paper_categories = Table(
    "paper_categories",
    Base.metadata,
    Column("paper_id", ForeignKey("papers.id", ondelete="CASCADE"), primary_key=True),
    Column("category_id", ForeignKey("categories.id", ondelete="CASCADE"), primary_key=True),
)


class Paper(Base):
    __tablename__ = "papers"

    id: Mapped[int] = mapped_column(primary_key=True)
    arxiv_id: Mapped[str] = mapped_column(String(32), unique=True, index=True, nullable=False)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    abstract: Mapped[str] = mapped_column(Text, nullable=False)
    primary_category_id: Mapped[int | None] = mapped_column(
        ForeignKey("categories.id", ondelete="SET NULL"), nullable=True
    )
    published_date: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_date: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    doi: Mapped[str | None] = mapped_column(String(256), nullable=True)
    journal_ref: Mapped[str | None] = mapped_column(Text, nullable=True)
    metadata_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    # Set on successful embedding, and left in place when a later revision
    # flips trained_status back to PENDING — so it always reads "when the
    # currently stored vector was written".
    trained_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    trained_status: Mapped[int | None] = mapped_column(
        Integer, nullable=True, default=TrainedStatus.PENDING, server_default="0"
    )
    raw_metadata: Mapped[dict] = mapped_column(JsonVariant, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    primary_category = relationship("Category", foreign_keys=[primary_category_id])
    authors = relationship(
        "Author", secondary=paper_authors, back_populates="papers", order_by=paper_authors.c.position
    )
    categories = relationship("Category", secondary=paper_categories, back_populates="papers")
    embedding = relationship("PaperEmbedding", back_populates="paper", uselist=False, cascade="all, delete-orphan")


class PaperEmbedding(Base):
    """pgvector storage path. Populated only when VECTOR_STORE=pgvector."""

    __tablename__ = "paper_embeddings"

    paper_id: Mapped[int] = mapped_column(
        ForeignKey("papers.id", ondelete="CASCADE"), primary_key=True
    )
    embedding: Mapped[list[float]] = mapped_column(Vector(settings.embedding_dim), nullable=False)
    metadata_: Mapped[dict] = mapped_column("metadata", JsonVariant, nullable=False, default=dict)

    paper = relationship("Paper", back_populates="embedding")
