"""Verify resource-policy migration preserves existing settings and can roll back."""
from pathlib import Path
from uuid import uuid4

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect, text

from app import db


def test_resource_policy_migration_preserves_existing_policy(monkeypatch):
    schema = 'test_migration_' + uuid4().hex
    original_engine = db.engine
    with original_engine.begin() as conn:
        conn.execute(text(f'CREATE SCHEMA {schema}'))
    isolated = create_engine(original_engine.url, connect_args={'options': f'-csearch_path={schema}'})
    monkeypatch.setattr(db, 'engine', isolated)
    root = Path(__file__).resolve().parents[1]
    config = Config(str(root / 'alembic.ini'))
    config.set_main_option('script_location', str(root / 'migrations'))
    try:
        command.upgrade(config, '0014')
        with isolated.begin() as conn:
            conn.execute(text("INSERT INTO scheduler_policies (id, weight_priority, updated_at) VALUES ('default', 3.25, CURRENT_TIMESTAMP)"))
        command.upgrade(config, 'head')
        with isolated.connect() as conn:
            row = conn.execute(text('SELECT * FROM scheduler_policies')).mappings().one()
            assert row['weight_priority'] == 3.25
            assert row['ram_guard_pct'] == 92
            assert row['ram_min_available_gb'] == 4
            assert row['memory_psi_guard_pct'] == 20
            assert row['protect_display_gpu'] is True
            assert row['auto_resource_recovery'] is True
            assert row['idle_cache_release_s'] == 300
            assert row['recovery_idle_s'] == 30
            assert row['recovery_cooldown_s'] == 60
        command.downgrade(config, '0014')
        assert 'ram_guard_pct' not in {c['name'] for c in inspect(isolated).get_columns('scheduler_policies')}
        with isolated.connect() as conn:
            assert conn.execute(text('SELECT weight_priority FROM scheduler_policies')).scalar_one() == 3.25
        command.upgrade(config, 'head')
    finally:
        isolated.dispose()
        with original_engine.begin() as conn:
            conn.execute(text(f'DROP SCHEMA {schema} CASCADE'))
