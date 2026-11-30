"""Store user-edited model descriptions (summary + tags) per host."""
from alembic import op
import sqlalchemy as sa

revision = '0021'
down_revision = '0020'
branch_labels = None
depends_on = None


def upgrade():
    op.add_column('nodes', sa.Column('model_notes', sa.JSON(), nullable=False, server_default='{}'))


def downgrade():
    op.drop_column('nodes', 'model_notes')
