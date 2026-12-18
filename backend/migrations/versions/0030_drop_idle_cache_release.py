"""Drop idle_cache_release_s: cache release is driven by queued GCC demand, not an idle timer."""
from alembic import op
import sqlalchemy as sa

revision = '0030'
down_revision = '0029'
branch_labels = None
depends_on = None


def upgrade():
    op.drop_column('scheduler_policies', 'idle_cache_release_s')


def downgrade():
    op.add_column('scheduler_policies', sa.Column('idle_cache_release_s', sa.Integer(), nullable=False,
                                                  server_default='600'))
