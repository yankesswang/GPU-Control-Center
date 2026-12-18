"""Add strict priority bands and drain-for-higher-priority settings to the scheduler policy."""
from alembic import op
import sqlalchemy as sa

revision = '0026'
down_revision = '0025'
branch_labels = None
depends_on = None


def upgrade():
    op.add_column('scheduler_policies', sa.Column('strict_priority_bands', sa.Boolean(), nullable=False, server_default='true'))
    op.add_column('scheduler_policies', sa.Column('band_promote_after_s', sa.Integer(), nullable=False, server_default='600'))
    op.add_column('scheduler_policies', sa.Column('drain_after_s', sa.Integer(), nullable=False, server_default='10'))
    op.add_column('scheduler_policies', sa.Column('drain_max_s', sa.Integer(), nullable=False, server_default='900'))


def downgrade():
    op.drop_column('scheduler_policies', 'drain_max_s')
    op.drop_column('scheduler_policies', 'drain_after_s')
    op.drop_column('scheduler_policies', 'band_promote_after_s')
    op.drop_column('scheduler_policies', 'strict_priority_bands')
