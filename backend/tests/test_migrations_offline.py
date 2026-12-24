"""Offline PostgreSQL SQL generation & live SQLite Alembic migration tests for 0032 and 0033."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import sqlalchemy as sa

BACKEND_DIR = Path(__file__).resolve().parents[1]
ALEMBIC_BIN = str(Path(sys.executable).parent / 'alembic')


def _run_alembic(args: list[str], *, env_overrides: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    if env_overrides:
        env.update(env_overrides)
    return subprocess.run(
        [ALEMBIC_BIN, *args],
        cwd=str(BACKEND_DIR),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_alembic_single_head_0035():
    res = _run_alembic(['heads'])
    assert res.returncode == 0, res.stderr
    lines = [line.strip() for line in res.stdout.splitlines() if line.strip()]
    assert lines == ['0035 (head)']


def test_alembic_offline_postgres_sql_includes_indexes_and_cascade():
    res = _run_alembic(
        ['upgrade', '0031:head', '--sql'],
        env_overrides={'DATABASE_URL': 'postgresql+psycopg://inference:test@localhost:5432/inference'},
    )
    assert res.returncode == 0, res.stderr
    sql = res.stdout
    for idx_name in (
        'ix_jobs_status_finished_at',
        'ix_jobs_status_lease_until',
        'ix_jobs_created_at',
    ):
        assert f'CREATE INDEX CONCURRENTLY IF NOT EXISTS {idx_name}' in sql
    assert 'ALTER TABLE events DROP CONSTRAINT events_job_id_fkey;' in sql
    assert (
        'ALTER TABLE events ADD CONSTRAINT events_job_id_fkey '
        'FOREIGN KEY(job_id) REFERENCES jobs (id) ON DELETE CASCADE;'
    ) in sql


def test_alembic_0032_sqlite_upgrade_downgrade_and_cascade(tmp_path):
    db_file = tmp_path / 'mig_test.db'
    db_url = f'sqlite:///{db_file}'
    env = {'DATABASE_URL': db_url}

    # Bootstrap the jobs/events schema via 0001 and 0011, stamp 0031 and apply 0032
    for args in (['upgrade', '0001'], ['stamp', '0010'], ['upgrade', '0011'], ['stamp', '0031'], ['upgrade', '0032']):
        res = _run_alembic(args, env_overrides=env)
        assert res.returncode == 0, f'{args} failed:\n{res.stdout}\n{res.stderr}'

    engine = sa.create_engine(db_url)
    try:
        insp = sa.inspect(engine)
        job_indexes = {idx['name'] for idx in insp.get_indexes('jobs')}
        expected_indexes = {
            'ix_jobs_status_finished_at',
            'ix_jobs_status_lease_until',
            'ix_jobs_created_at',
        }
        assert expected_indexes.issubset(job_indexes)

        fks = [fk for fk in insp.get_foreign_keys('events') if fk.get('constrained_columns') == ['job_id']]
        assert len(fks) == 1
        assert fks[0].get('options', {}).get('ondelete') == 'CASCADE'

        # Verify actual ON DELETE CASCADE behavior on SQLite with foreign_keys=ON
        with engine.begin() as conn:
            conn.execute(sa.text('PRAGMA foreign_keys = ON'))
            conn.execute(sa.text(
                "INSERT INTO jobs (id, name, source, model, priority, steps, status, progress, created_at) "
                "VALUES ('j-1', 'n', 'api', 'demo.progress', 0, 1, 'queued', 0.0, '2026-12-20T00:00:00Z')"
            ))
            conn.execute(sa.text(
                "INSERT INTO events (id, job_id, message, created_at) "
                "VALUES (1, 'j-1', 'hello', '2026-12-20T00:00:00Z')"
            ))
            conn.execute(sa.text("DELETE FROM jobs WHERE id = 'j-1'"))
            remaining = conn.execute(sa.text('SELECT COUNT(*) FROM events')).scalar_one()
            assert remaining == 0
    finally:
        engine.dispose()

    # Downgrade -1 removes the 3 indexes and ON DELETE CASCADE
    res_down = _run_alembic(['downgrade', '-1'], env_overrides=env)
    assert res_down.returncode == 0, f'downgrade failed:\n{res_down.stdout}\n{res_down.stderr}'

    engine = sa.create_engine(db_url)
    try:
        insp = sa.inspect(engine)
        job_indexes_down = {idx['name'] for idx in insp.get_indexes('jobs')}
        assert not (expected_indexes & job_indexes_down)
        fks_down = [fk for fk in insp.get_foreign_keys('events') if fk.get('constrained_columns') == ['job_id']]
        assert len(fks_down) == 1
        assert not fks_down[0].get('options', {}).get('ondelete')
    finally:
        engine.dispose()

    # The abbreviated setup stamped past the policy-table migration.
    with engine.begin() as conn:
        conn.execute(sa.text('CREATE TABLE scheduler_policies (id VARCHAR PRIMARY KEY)'))

    # Re-upgrade to head succeeds cleanly
    res_up2 = _run_alembic(['upgrade', 'head'], env_overrides=env)
    assert res_up2.returncode == 0, f're-upgrade failed:\n{res_up2.stdout}\n{res_up2.stderr}'

    engine = sa.create_engine(db_url)
    try:
        insp = sa.inspect(engine)
        assert 'idle_cache_release_s' in {c['name'] for c in insp.get_columns('scheduler_policies')}
        assert 'sensor_temps' in {c['name'] for c in insp.get_columns('hardware_samples')}
        job_indexes_up2 = {idx['name'] for idx in insp.get_indexes('jobs')}
        assert expected_indexes.issubset(job_indexes_up2)
    finally:
        engine.dispose()


def test_alembic_0033_vram_records_upgrade_and_downgrade(tmp_path):
    db_url = f"sqlite:///{tmp_path / 'mig_0033.db'}"
    env = {'DATABASE_URL': db_url}
    for args in (['upgrade', '0001'], ['stamp', '0032'], ['upgrade', '0033']):
        res = _run_alembic(args, env_overrides=env)
        assert res.returncode == 0, f'{args} failed:\n{res.stdout}\n{res.stderr}'
    engine = sa.create_engine(db_url)
    try:
        tables = set(sa.inspect(engine).get_table_names())
        assert {'model_vram_records', 'model_vram_baselines'} <= tables
    finally:
        engine.dispose()
    res = _run_alembic(['downgrade', '0032'], env_overrides=env)
    assert res.returncode == 0, res.stderr
    engine = sa.create_engine(db_url)
    try:
        tables = set(sa.inspect(engine).get_table_names())
        assert not ({'model_vram_records', 'model_vram_baselines'} & tables)
    finally:
        engine.dispose()
