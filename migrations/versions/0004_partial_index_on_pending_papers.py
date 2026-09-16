"""partial index on papers pending embedding

Every ingestion run asks "which rows still owe a vector?" (trained_status = 0).
A partial index covering only that value stays tiny — in steady state it holds
almost nothing, since rows leave it as soon as they are embedded — while a
plain index on a two-value column would be as large as the table and rarely
chosen by the planner.

Revision ID: 0004
Revises: 0003
Create Date: 2026-09-16

"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0004"
down_revision: Union[str, None] = "0003"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_index(
        "ix_papers_pending",
        "papers",
        ["id"],
        postgresql_where=sa.text("trained_status = 0"),
    )


def downgrade() -> None:
    op.drop_index("ix_papers_pending", table_name="papers")
