"""Per-host switch: start the preferred LLM runtime automatically when it is offline."""
from alembic import op
import sqlalchemy as sa

revision = '0022'
down_revision = '0021'
branch_labels = None
depends_on = None


def upgrade():
    op.add_column('nodes', sa.Column('runtime_autostart', sa.Boolean(), nullable=False, server_default='true'))


def downgrade():
    op.drop_column('nodes', 'runtime_autostart')
