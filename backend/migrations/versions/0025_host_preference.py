"""Add user-selectable host preference (local/remote/compute/custom order) to the scheduler policy."""
from alembic import op
import sqlalchemy as sa

revision = '0025'
down_revision = '0024'
branch_labels = None
depends_on = None


def upgrade():
    op.add_column('scheduler_policies', sa.Column('host_preference', sa.String(32), nullable=False, server_default='auto'))
    op.add_column('scheduler_policies', sa.Column('host_preference_order', sa.JSON(), nullable=False, server_default='[]'))
    op.add_column('scheduler_policies', sa.Column('weight_host_preference', sa.Float(), nullable=False, server_default='3.0'))


def downgrade():
    op.drop_column('scheduler_policies', 'weight_host_preference')
    op.drop_column('scheduler_policies', 'host_preference_order')
    op.drop_column('scheduler_policies', 'host_preference')
