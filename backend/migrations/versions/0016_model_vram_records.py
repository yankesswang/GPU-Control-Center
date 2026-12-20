"""Record measured per-model VRAM on each host, and load baselines used to measure it."""
from alembic import op
import sqlalchemy as sa

revision = '0016'
down_revision = '0015'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        'model_vram_records',
        sa.Column('node_id', sa.String(100), sa.ForeignKey('nodes.id', ondelete='CASCADE'), primary_key=True),
        sa.Column('model_id', sa.String(300), primary_key=True),
        sa.Column('measured_mb', sa.Float(), nullable=False),
        sa.Column('method', sa.String(16), nullable=False),
        sa.Column('job_id', sa.String(36), nullable=True),
        sa.Column('measured_at', sa.DateTime(timezone=True), nullable=False),
    )
    op.create_table(
        'model_vram_baselines',
        sa.Column('job_id', sa.String(36), sa.ForeignKey('jobs.id', ondelete='CASCADE'), primary_key=True),
        sa.Column('node_id', sa.String(100), nullable=False),
        sa.Column('model_id', sa.String(300), nullable=False),
        sa.Column('baseline_mb', sa.Float(), nullable=False),
        sa.Column('baseline_at', sa.DateTime(timezone=True), nullable=False),
        sa.Column('captured_at', sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index('ix_model_vram_baselines_node_id', 'model_vram_baselines', ['node_id'])


def downgrade() -> None:
    op.drop_index('ix_model_vram_baselines_node_id', table_name='model_vram_baselines')
    op.drop_table('model_vram_baselines')
    op.drop_table('model_vram_records')
