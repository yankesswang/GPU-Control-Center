"""Track optional per-GPU slot assignment for GPU-pinned concurrent jobs."""
from alembic import op
import sqlalchemy as sa

revision = '0023'
down_revision = '0022'
branch_labels = None
depends_on = None


def upgrade():
    op.add_column('jobs', sa.Column('assigned_gpu_index', sa.Integer(), nullable=True))
    op.create_index('ix_jobs_node_status_gpu', 'jobs', ['node_id', 'status', 'assigned_gpu_index'])


def downgrade():
    op.drop_index('ix_jobs_node_status_gpu', table_name='jobs')
    op.drop_column('jobs', 'assigned_gpu_index')
