"""Add host responsiveness guards to central scheduling policy."""
from alembic import op
import sqlalchemy as sa

revision = '0015'
down_revision = '0014'
branch_labels = None
depends_on = None


def upgrade():
    for name, default in [('ram_guard_pct', '92.0'), ('ram_min_available_gb', '4.0'), ('memory_psi_guard_pct', '20.0')]:
        op.add_column('scheduler_policies', sa.Column(name, sa.Float(), nullable=False, server_default=default))
    op.add_column('scheduler_policies', sa.Column('protect_display_gpu', sa.Boolean(), nullable=False, server_default='true'))


def downgrade():
    for name in ['protect_display_gpu', 'memory_psi_guard_pct', 'ram_min_available_gb', 'ram_guard_pct']:
        op.drop_column('scheduler_policies', name)
