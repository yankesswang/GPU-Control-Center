"""Add KV-cache/prefix affinity weight and circuit breaker policy fields."""
from alembic import op
import sqlalchemy as sa

revision = '0020'
down_revision = '0019'
branch_labels = None
depends_on = None


def upgrade():
    op.add_column(
        'scheduler_policies',
        sa.Column('weight_cache_affinity', sa.Float(), nullable=False, server_default='1.6'),
    )
    op.add_column(
        'scheduler_policies',
        sa.Column('circuit_breaker_threshold', sa.Integer(), nullable=False, server_default='3'),
    )
    op.add_column(
        'scheduler_policies',
        sa.Column('circuit_breaker_cooldown_s', sa.Integer(), nullable=False, server_default='60'),
    )


def downgrade():
    op.drop_column('scheduler_policies', 'circuit_breaker_cooldown_s')
    op.drop_column('scheduler_policies', 'circuit_breaker_threshold')
    op.drop_column('scheduler_policies', 'weight_cache_affinity')
