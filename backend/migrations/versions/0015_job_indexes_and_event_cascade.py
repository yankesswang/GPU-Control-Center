"""Add hot query indexes on jobs and ON DELETE CASCADE on events.job_id."""
from alembic import context, op
import sqlalchemy as sa

revision = '0015'
down_revision = '0014'
branch_labels = None
depends_on = None


def _replace_events_job_fk(*, ondelete: str | None) -> None:
    fk_kwargs = {'ondelete': ondelete} if ondelete else {}
    if context.is_offline_mode():
        op.drop_constraint('events_job_id_fkey', 'events', type_='foreignkey')
        op.create_foreign_key(
            'events_job_id_fkey',
            'events',
            'jobs',
            ['job_id'],
            ['id'],
            **fk_kwargs,
        )
        return

    bind = op.get_bind()
    inspector = sa.inspect(bind)
    fks = [
        fk for fk in inspector.get_foreign_keys('events')
        if fk.get('constrained_columns') == ['job_id']
    ]
    if bind.dialect.name == 'sqlite':
        naming = {'fk': 'fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s'}
        with op.batch_alter_table('events', naming_convention=naming) as batch_op:
            for fk in fks:
                fk_name = fk.get('name') or 'fk_events_job_id_jobs'
                batch_op.drop_constraint(fk_name, type_='foreignkey')
            batch_op.create_foreign_key(
                'events_job_id_fkey',
                'jobs',
                ['job_id'],
                ['id'],
                **fk_kwargs,
            )
    else:
        for fk in fks:
            if fk.get('name'):
                op.drop_constraint(fk['name'], 'events', type_='foreignkey')
        op.create_foreign_key(
            'events_job_id_fkey',
            'events',
            'jobs',
            ['job_id'],
            ['id'],
            **fk_kwargs,
        )


def upgrade():
    op.create_index('ix_jobs_status_finished_at', 'jobs', ['status', 'finished_at'])
    op.create_index('ix_jobs_node_status', 'jobs', ['node_id', 'status'])
    op.create_index('ix_jobs_status_lease_until', 'jobs', ['status', 'lease_until'])
    op.create_index('ix_jobs_created_at', 'jobs', ['created_at'])
    _replace_events_job_fk(ondelete='CASCADE')


def downgrade():
    _replace_events_job_fk(ondelete=None)
    op.drop_index('ix_jobs_created_at', table_name='jobs')
    op.drop_index('ix_jobs_status_lease_until', table_name='jobs')
    op.drop_index('ix_jobs_node_status', table_name='jobs')
    op.drop_index('ix_jobs_status_finished_at', table_name='jobs')
