"""rename papers.embedded_at to trained_at and add trained_status

trained_status tracks whether a row is reflected in the vector store yet:
0 = pending, 1 = done. Ingestion sets PENDING on insert and on any revision
that changes metadata_hash; the embedding phase sets DONE once the vector is
stored. Rows that already carry an embedding timestamp are backfilled to DONE
so this migration doesn't trigger a spurious full re-embed.

Revision ID: 0003
Revises: 0002
Create Date: 2026-09-16

"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0003"
down_revision: Union[str, None] = "0002"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.alter_column("papers", "embedded_at", new_column_name="trained_at")
    op.add_column(
        "papers",
        sa.Column("trained_status", sa.Integer(), nullable=True, server_default="0"),
    )
    op.execute("UPDATE papers SET trained_status = 1 WHERE trained_at IS NOT NULL")


def downgrade() -> None:
    op.drop_column("papers", "trained_status")
    op.alter_column("papers", "trained_at", new_column_name="embedded_at")
