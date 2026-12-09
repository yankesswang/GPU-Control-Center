"""Add dynamic compute power and idle routing weights to scheduler_policies."""
from alembic import op
import sqlalchemy as sa

revision = '0019'
down_revision = '0018'
branch_labels = None
depends_on = None


def upgrade():
    op.add_column(
        'scheduler_policies',
        sa.Column('weight_compute', sa.Float(), nullable=False, server_default='1.8'),
    )
    op.add_column(
        'scheduler_policies',
        sa.Column('weight_idle', sa.Float(), nullable=False, server_default='2.2'),
    )


def downgrade():
    op.drop_column('scheduler_policies', 'weight_idle')
    op.drop_column('scheduler_policies', 'weight_compute')
