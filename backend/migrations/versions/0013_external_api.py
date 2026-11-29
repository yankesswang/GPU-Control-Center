"""Add external API support: token API scopes, job idempotency keys, and job artifacts."""
from alembic import op
import sqlalchemy as sa

revision = '0013'
down_revision = '0012'
branch_labels = None
depends_on = None


def upgrade():
    op.add_column(
        'mcp_tokens',
        sa.Column('allowed_apis', sa.JSON(), nullable=False, server_default='["mcp", "api"]'),
    )
    op.add_column(
        'jobs',
        sa.Column('idempotency_key', sa.String(128), nullable=True),
    )
    op.create_index(
        'uq_jobs_source_idempotency',
        'jobs',
        ['source', 'idempotency_key'],
        unique=True,
        postgresql_where=sa.text('idempotency_key IS NOT NULL'),
    )
    op.create_table(
        'job_artifacts',
        sa.Column('id', sa.String(36), primary_key=True),
        sa.Column('job_id', sa.String(36), sa.ForeignKey('jobs.id', ondelete='CASCADE'), nullable=False),
        sa.Column('filename', sa.String(255), nullable=False),
        sa.Column('mime_type', sa.String(100), nullable=False),
        sa.Column('size_bytes', sa.BigInteger(), nullable=False),
        sa.Column('width', sa.Integer(), nullable=True),
        sa.Column('height', sa.Integer(), nullable=True),
        sa.Column('sha256', sa.String(64), nullable=False),
        sa.Column('storage_path', sa.String(500), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index('ix_job_artifacts_job_id', 'job_artifacts', ['job_id'])


def downgrade():
    op.drop_index('ix_job_artifacts_job_id', table_name='job_artifacts')
    op.drop_table('job_artifacts')
    op.drop_index('uq_jobs_source_idempotency', table_name='jobs')
    op.drop_column('jobs', 'idempotency_key')
    op.drop_column('mcp_tokens', 'allowed_apis')
