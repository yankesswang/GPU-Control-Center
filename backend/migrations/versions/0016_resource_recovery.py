"""Enable bounded automatic idle-model recovery in the central scheduler."""
from alembic import op
import sqlalchemy as sa

revision = '0016'
down_revision = '0015'
branch_labels = None
depends_on = None


def upgrade():
    op.add_column('scheduler_policies', sa.Column('auto_resource_recovery', sa.Boolean(), nullable=False, server_default='true'))
    op.add_column('scheduler_policies', sa.Column('recovery_idle_s', sa.Integer(), nullable=False, server_default='30'))
    op.add_column('scheduler_policies', sa.Column('recovery_cooldown_s', sa.Integer(), nullable=False, server_default='60'))


def downgrade():
    for name in ('recovery_cooldown_s', 'recovery_idle_s', 'auto_resource_recovery'):
        op.drop_column('scheduler_policies', name)
