"""Add hot query indexes on jobs and ON DELETE CASCADE on events.job_id.

(node_id, status) is already served by ix_jobs_node_status_gpu (0023), whose prefix it is.
On PostgreSQL the indexes build CONCURRENTLY so jobs stays writable (see 0028 and the 12-10 stall).
"""
from alembic import context, op
import sqlalchemy as sa

revision = '0032'
down_revision = '0031'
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


_INDEXES = {
    'ix_jobs_status_finished_at': ['status', 'finished_at'],
    'ix_jobs_status_lease_until': ['status', 'lease_until'],
    'ix_jobs_created_at': ['created_at'],
}


def _is_postgres() -> bool:
    return context.get_context().dialect.name == 'postgresql'


def upgrade():
    if _is_postgres():
        with op.get_context().autocommit_block():
            for name, columns in _INDEXES.items():
                op.create_index(name, 'jobs', columns, postgresql_concurrently=True, if_not_exists=True)
    else:
        for name, columns in _INDEXES.items():
            op.create_index(name, 'jobs', columns)
    _replace_events_job_fk(ondelete='CASCADE')


def downgrade():
    _replace_events_job_fk(ondelete=None)
    if _is_postgres():
        with op.get_context().autocommit_block():
            for name in _INDEXES:
                op.drop_index(name, table_name='jobs', postgresql_concurrently=True, if_exists=True)
    else:
        for name in _INDEXES:
            op.drop_index(name, table_name='jobs')
