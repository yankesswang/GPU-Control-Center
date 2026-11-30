"""Persist non-secret SSH key auto-connect targets on remote nodes."""
from alembic import op
import sqlalchemy as sa

revision = '0017'
down_revision = '0016'
branch_labels = None
depends_on = None


def upgrade():
    op.add_column('nodes', sa.Column('ssh_username', sa.String(length=128), nullable=True))
    op.add_column('nodes', sa.Column('ssh_port', sa.Integer(), nullable=False, server_default='22'))
    op.add_column('nodes', sa.Column('ssh_auto_connect', sa.Boolean(), nullable=False, server_default='false'))


def downgrade():
    for name in ('ssh_auto_connect', 'ssh_port', 'ssh_username'):
        op.drop_column('nodes', name)
