"""Let a user keep specific GPUs of a host for personal use, outside scheduler placement."""
from alembic import op
import sqlalchemy as sa

revision = '0027'
down_revision = '0026'
branch_labels = None
depends_on = None


def upgrade():
    op.add_column('nodes', sa.Column('reserved_gpus', sa.JSON(), nullable=False, server_default='[]'))


def downgrade():
    op.drop_column('nodes', 'reserved_gpus')
