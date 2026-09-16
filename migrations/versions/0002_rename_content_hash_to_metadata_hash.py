"""rename papers.content_hash to papers.metadata_hash

The hash now covers every persisted field (authors, categories, doi, dates)
rather than just title+abstract, so a metadata-only revision also invalidates
the stored embedding's source metadata. Values are carried over as-is, so the
first ingestion run after this migration sees every pre-existing row as
changed and re-embeds it once.

Revision ID: 0002
Revises: 0001
Create Date: 2026-09-16

"""
from typing import Sequence, Union

from alembic import op

revision: str = "0002"
down_revision: Union[str, None] = "0001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.drop_index("ix_papers_content_hash", table_name="papers")
    op.alter_column("papers", "content_hash", new_column_name="metadata_hash")
    op.create_index("ix_papers_metadata_hash", "papers", ["metadata_hash"])


def downgrade() -> None:
    op.drop_index("ix_papers_metadata_hash", table_name="papers")
    op.alter_column("papers", "metadata_hash", new_column_name="content_hash")
    op.create_index("ix_papers_content_hash", "papers", ["content_hash"])
