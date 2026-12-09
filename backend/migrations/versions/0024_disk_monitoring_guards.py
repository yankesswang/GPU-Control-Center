"""Add disk usage history columns and scheduler disk protection guardrails."""
from alembic import op
import sqlalchemy as sa

revision = '0024'
down_revision = '0023'
branch_labels = None
depends_on = None


def upgrade():
    op.add_column('hardware_samples', sa.Column('disk_free_gb', sa.Float(), nullable=True))
    op.add_column('hardware_samples', sa.Column('disk_total_gb', sa.Float(), nullable=True))
    op.add_column('scheduler_policies', sa.Column('disk_guard_pct', sa.Float(), nullable=False, server_default='95.0'))
    op.add_column('scheduler_policies', sa.Column('disk_min_free_gb', sa.Float(), nullable=False, server_default='10.0'))


def downgrade():
    op.drop_column('scheduler_policies', 'disk_min_free_gb')
    op.drop_column('scheduler_policies', 'disk_guard_pct')
    op.drop_column('hardware_samples', 'disk_total_gb')
    op.drop_column('hardware_samples', 'disk_free_gb')
