"""Keep user-edited host names across agent heartbeats."""
from alembic import op
import sqlalchemy as sa

revision = '0018'
down_revision = '0017'
branch_labels = None
depends_on = None


def upgrade():
    op.add_column('nodes', sa.Column('name_customized', sa.Boolean(), nullable=False, server_default='false'))


def downgrade():
    op.drop_column('nodes', 'name_customized')
