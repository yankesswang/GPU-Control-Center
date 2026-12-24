"""Configure proactive ComfyUI cache recovery."""
from alembic import op
import sqlalchemy as sa

revision = '0035'
down_revision = '0034'
branch_labels = None
depends_on = None


def upgrade():
    op.add_column('scheduler_policies', sa.Column('idle_cache_release_s', sa.Integer(),
                                                  nullable=False, server_default='300'))


def downgrade():
    op.drop_column('scheduler_policies', 'idle_cache_release_s')
