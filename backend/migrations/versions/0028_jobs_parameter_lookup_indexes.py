"""Index the jobs.parameters keys the claim path filters on.

`parameters` holds whole prompts, so a filter on `parameters ->> 'model_action'` detoasted every completed job of a
host: about 4-13 s per lookup on 37k jobs, run inside the claim's node lock. On 2026-12-10 the resource-recovery
lookups held that lock for over 10 minutes and stalled all dispatch.
"""
from alembic import op

revision = '0028'
down_revision = '0027'
branch_labels = None
depends_on = None

_INDEXES = {
    'ix_jobs_param_model_action': "(parameters ->> 'model_action')",
    'ix_jobs_param_recovery_for_job_id': "(parameters ->> 'recovery_for_job_id')",
}


def upgrade():
    # CONCURRENTLY keeps jobs writable while the index builds; it cannot run inside a transaction.
    with op.get_context().autocommit_block():
        for name, expr in _INDEXES.items():
            op.execute(f'CREATE INDEX CONCURRENTLY IF NOT EXISTS {name} ON jobs ({expr})')


def downgrade():
    with op.get_context().autocommit_block():
        for name in _INDEXES:
            op.execute(f'DROP INDEX CONCURRENTLY IF EXISTS {name}')
