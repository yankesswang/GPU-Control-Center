"""Unit and isolated-PostgreSQL regression tests for M3: energy.py, hardware_history.py,
node_status.py, and scheduler.py.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from uuid import uuid4

from sqlalchemy import create_engine, select, text
from sqlalchemy.orm import sessionmaker

from app import energy, hardware_history, node_status, scheduler
from app.db import Base, engine
from app.models import HardwareEvent, HardwareSample, Job, Node, PowerSample, SchedulerPolicy, TariffSetting


@pytest.fixture
def db_session():
    # Analytics use PostgreSQL JSON functions, so run against an isolated PostgreSQL schema.
    schema = 'test_' + uuid4().hex
    with engine.begin() as conn:
        conn.execute(text(f'CREATE SCHEMA {schema}'))
    eng = create_engine(engine.url, connect_args={'options': f'-csearch_path={schema}'})
    Base.metadata.create_all(eng)
    SessionLocal = sessionmaker(eng, expire_on_commit=False)
    try:
        with SessionLocal() as db:
            yield db
    finally:
        eng.dispose()
        with engine.begin() as conn:
            conn.execute(text(f'DROP SCHEMA {schema} CASCADE'))


# ---------------------------------------------------------------------------
# 1. energy.py (H18, M8, R5)
# ---------------------------------------------------------------------------

def test_energy_multinode_24h_observed_hours_and_cluster_power(db_session):
    now_utc = energy.now()
    db_session.add(TariffSetting(
        id='default',
        tariff_mode='flat',
        flat_rate=3.0,
        pue_factor=1.0,
        base_host_watts=0.0,
        tax_rate_pct=0.0,
        fixed_monthly_charge=0.0,
    ))
    db_session.add_all([
        Node(id='node-1', name='Node 1', mode='host', maintenance=False, last_seen=now_utc, metrics={'simulated': False}),
        Node(id='node-2', name='Node 2', mode='host', maintenance=False, last_seen=now_utc, metrics={'simulated': False}),
    ])
    # 24 contiguous 1-hour samples over the exact same 24h window on BOTH nodes
    for h in range(24):
        ts = now_utc - timedelta(hours=24 - h) + timedelta(minutes=1)
        db_session.add(PowerSample(
            node_id='node-1', node_name='Node 1', recorded_at=ts, interval_s=3600.0,
            gpu_power_w=200.0, gpu_count=1, simulated=False,
        ))
        db_session.add(PowerSample(
            node_id='node-2', node_name='Node 2', recorded_at=ts, interval_s=3600.0,
            gpu_power_w=300.0, gpu_count=1, simulated=False,
        ))
    db_session.commit()

    res = energy.compute_energy_analytics(db_session, range_key='24h', include_simulated=False)
    # Union of intervals across 2 concurrent nodes over 24h MUST be 24.0h, NOT 48.0h
    assert res['summary']['observed_hours'] == pytest.approx(24.0, abs=0.01)
    # Cluster power sums concurrent nodes per time slot (200W + 300W = 500W)
    assert res['summary']['stats']['mean_w'] == pytest.approx(500.0, abs=1.0)
    # Total kWh = (200 + 300) W * 24h / 1000 = 12.0 kWh
    assert res['summary']['total_kwh'] == pytest.approx(12.0, abs=0.05)


def test_energy_local_timezone_bucket_alignment(db_session):
    now_utc = energy.now().replace(hour=12, minute=0, second=0, microsecond=0)
    db_session.add(TariffSetting(
        id='default',
        tariff_mode='flat',
        flat_rate=3.0,
        timezone_offset_hours=8.0,
        pue_factor=1.0,
        base_host_watts=0.0,
    ))
    # Two samples on the SAME UTC date (yesterday) that straddle 16:00 UTC (= 00:00 UTC+8):
    #   15:00 UTC -> 23:00 UTC+8 (local day D)
    #   17:00 UTC -> 01:00 UTC+8 (local day D+1)
    base_day = (now_utc - timedelta(days=2)).replace(hour=0, minute=0, second=0, microsecond=0)
    ts_before_midnight = base_day + timedelta(hours=15)
    ts_after_midnight = base_day + timedelta(hours=17)
    db_session.add_all([
        PowerSample(
            node_id='n1', node_name='N1', recorded_at=ts_before_midnight,
            interval_s=30.0, gpu_power_w=100.0, gpu_count=1, simulated=False,
        ),
        PowerSample(
            node_id='n1', node_name='N1', recorded_at=ts_after_midnight,
            interval_s=30.0, gpu_power_w=100.0, gpu_count=1, simulated=False,
        ),
    ])
    db_session.commit()

    res = energy.compute_energy_analytics(db_session, range_key='30d', include_simulated=False)
    labels = [pt['label'] for pt in res['timeseries']]
    expected_before = (ts_before_midnight + timedelta(hours=8)).strftime('%m/%d')
    expected_after = (ts_after_midnight + timedelta(hours=8)).strftime('%m/%d')
    assert expected_before != expected_after
    assert labels == [expected_before, expected_after]


def test_energy_stratified_downsampling_never_drops_sparse_node(db_session):
    base = energy.now() - timedelta(hours=2)
    # node-heavy has 8 samples; node-sparse has 2 samples -> total=10, max_rows=5 -> stride=2
    for i in range(8):
        db_session.add(PowerSample(
            node_id='node-heavy', node_name='Heavy', recorded_at=base + timedelta(minutes=i),
            interval_s=4.0, gpu_power_w=150.0, gpu_count=1, simulated=False,
        ))
    for i in range(2):
        db_session.add(PowerSample(
            node_id='node-sparse', node_name='Sparse', recorded_at=base + timedelta(minutes=i * 3),
            interval_s=4.0, gpu_power_w=100.0, gpu_count=1, simulated=False,
        ))
    db_session.commit()

    samples, total_rows, scale_by_node = energy._fetch_downsampled_samples(
        db_session,
        PowerSample,
        start_utc=None,
        node_id=None,
        include_simulated=False,
        max_rows=5,
    )
    assert total_rows == 10
    kept_nodes = {s.node_id for s in samples}
    assert kept_nodes == {'node-heavy', 'node-sparse'}
    assert scale_by_node['node-heavy'] == pytest.approx(2.0)
    assert scale_by_node['node-sparse'] == pytest.approx(2.0)


def test_energy_flat_tariff_omits_peak_exposure_insight(db_session):
    # Weekday peak hour (18:00 local UTC+8 -> 10:00 UTC on a Wednesday)
    ts_peak = energy.now() - timedelta(hours=1)
    db_session.add(TariffSetting(
        id='default',
        tariff_mode='flat',
        flat_rate=1.0,       # flat < TOU peak so flat_equivalent_cost < tou_equivalent_cost
        peak_rate=8.0,
        off_peak_rate=2.0,
        non_summer_peak_rate=8.0,
        non_summer_off_peak_rate=2.0,
        peak_start_hour=0,
        peak_end_hour=24,
        weekend_off_peak=False,
        timezone_offset_hours=0.0,
    ))
    db_session.add(PowerSample(
        node_id='n1', node_name='N1', recorded_at=ts_peak,
        interval_s=3600.0, gpu_power_w=300.0, gpu_count=1, simulated=False,
    ))
    db_session.commit()

    res = energy.compute_energy_analytics(db_session, range_key='24h', include_simulated=False)
    insight_ids = [ins['id'] for ins in res['insights']]
    assert 'peak_exposure' not in insight_ids


def test_energy_available_nodes_excludes_demo_when_include_simulated_false(db_session, monkeypatch):
    monkeypatch.setenv('ENABLE_DEMO', 'true')
    now_utc = energy.now()
    db_session.add_all([
        Node(id='demo-node', name='Demo Node', mode='demo', maintenance=False, last_seen=now_utc, metrics={'simulated': True}),
        Node(id='sim-flag-node', name='Sim Flag Node', mode='host', maintenance=False, last_seen=now_utc, metrics={'simulated': True}),
        Node(id='real-node', name='Real Node', mode='host', maintenance=False, last_seen=now_utc, metrics={'simulated': False}),
        PowerSample(node_id='sim-hist', node_name='Sim Hist', recorded_at=now_utc, interval_s=4.0, gpu_power_w=50.0, gpu_count=1, simulated=True),
        PowerSample(node_id='real-hist', node_name='Real Hist', recorded_at=now_utc, interval_s=4.0, gpu_power_w=50.0, gpu_count=1, simulated=False),
    ])
    db_session.commit()

    res_real = energy.compute_energy_analytics(db_session, range_key='24h', include_simulated=False)
    real_ids = {n['id'] for n in res_real['available_nodes']}
    assert real_ids == {'real-node', 'real-hist'}

    res_all = energy.compute_energy_analytics(db_session, range_key='24h', include_simulated=True)
    all_ids = {n['id'] for n in res_all['available_nodes']}
    assert all_ids == {'demo-node', 'sim-flag-node', 'real-node', 'sim-hist', 'real-hist'}


def test_energy_prune_old_power_samples(db_session):
    now_utc = energy.now()
    for i in range(5):
        db_session.add(PowerSample(
            node_id='n1', node_name='N1',
            recorded_at=now_utc - timedelta(days=400 + i),
            interval_s=4.0, gpu_power_w=100.0, gpu_count=1, simulated=False,
        ))
    for i in range(2):
        db_session.add(PowerSample(
            node_id='n1', node_name='N1',
            recorded_at=now_utc - timedelta(days=10 + i),
            interval_s=4.0, gpu_power_w=100.0, gpu_count=1, simulated=False,
        ))
    db_session.commit()

    # Disabled when retention_days <= 0
    assert energy.prune_old_power_samples(db_session, retention_days=0, limit=5000) == 0
    # Batched delete capped at limit=3
    assert energy.prune_old_power_samples(db_session, retention_days=365, limit=3) == 3
    assert energy.prune_old_power_samples(db_session, retention_days=365, limit=3) == 2
    assert energy.prune_old_power_samples(db_session, retention_days=365, limit=3) == 0
    remaining = db_session.scalars(select(PowerSample)).all()
    assert len(remaining) == 2


# ---------------------------------------------------------------------------
# 2. hardware_history.py (H18, M8, R5)
# ---------------------------------------------------------------------------

def test_hardware_insights_mixed_nvidia_and_apple_silicon_none_util(db_session):
    now_utc = hardware_history.now()
    db_session.add(TariffSetting(id='default'))
    db_session.add_all([
        Node(id='nv-node', name='NV Node', mode='host', maintenance=False, last_seen=now_utc, metrics={'simulated': False}),
        Node(id='mac-node', name='Mac Node', mode='host', maintenance=False, last_seen=now_utc, metrics={'simulated': False}),
    ])
    # 2 NVIDIA GPUs (avg_util=90 and 10) + 1 Apple Silicon GPU (utilization=None)
    db_session.add(HardwareSample(
        node_id='nv-node', node_name='NV Node', recorded_at=now_utc - timedelta(minutes=5),
        interval_s=4.0, cpu_percent=20.0, ram_percent=30.0, gpu_count=2,
        avg_gpu_util=50.0, max_gpu_util=90.0, avg_gpu_temp_c=55.0, max_gpu_temp_c=60.0,
        per_gpu=[
            {'index': 0, 'name': 'RTX 4090 A', 'unified_memory': False, 'utilization': 90.0, 'temperature_c': 60.0, 'memory_used_mb': 8000.0, 'memory_total_mb': 24576.0},
            {'index': 1, 'name': 'RTX 4090 B', 'unified_memory': False, 'utilization': 10.0, 'temperature_c': 50.0, 'memory_used_mb': 1000.0, 'memory_total_mb': 24576.0},
        ],
        simulated=False,
    ))
    db_session.add(HardwareSample(
        node_id='mac-node', node_name='Mac Node', recorded_at=now_utc - timedelta(minutes=5),
        interval_s=4.0, cpu_percent=15.0, ram_percent=40.0, gpu_count=1,
        avg_gpu_util=None, max_gpu_util=None, avg_gpu_temp_c=None, max_gpu_temp_c=None,
        per_gpu=[
            {'index': 0, 'name': 'Apple M3 Max', 'unified_memory': True, 'utilization': None, 'temperature_c': None, 'memory_used_mb': 32000.0, 'memory_total_mb': 65536.0},
        ],
        simulated=False,
    ))
    db_session.commit()

    # Must not raise TypeError when comparing GPU profiles where Apple Silicon has avg_util=None
    res = hardware_history.compute_hardware_analytics(db_session, range_key='24h', include_simulated=False)
    insight_ids = [ins['id'] for ins in res['insights']]
    assert 'hw_gpu_imbalance' in insight_ids


def test_hardware_severity_aware_debounce_allows_escalation(db_session):
    t0 = hardware_history.now() - timedelta(minutes=10)
    ev1 = hardware_history._emit_debounced_event(
        db_session, ts=t0, node_id='n1', node_name='N1', gpu_index=0,
        severity='warning', event_type='high_temp', metric_name='temperature_c',
        metric_value=78.0, threshold=76.0, message='warn', simulated=False,
    )
    db_session.flush()
    assert ev1 is not None

    # Same severity within 300s debounce window -> suppressed
    ev2 = hardware_history._emit_debounced_event(
        db_session, ts=t0 + timedelta(seconds=60), node_id='n1', node_name='N1', gpu_index=0,
        severity='warning', event_type='high_temp', metric_name='temperature_c',
        metric_value=79.0, threshold=76.0, message='warn again', simulated=False,
    )
    assert ev2 is None

    # Severity escalation (warning -> critical) within 300s -> MUST NOT be suppressed
    ev3 = hardware_history._emit_debounced_event(
        db_session, ts=t0 + timedelta(seconds=120), node_id='n1', node_name='N1', gpu_index=0,
        severity='critical', event_type='high_temp', metric_name='temperature_c',
        metric_value=85.0, threshold=83.0, message='crit', simulated=False,
    )
    db_session.flush()
    assert ev3 is not None
    assert ev3.severity == 'critical'

    # Subsequent critical within 300s -> suppressed
    ev4 = hardware_history._emit_debounced_event(
        db_session, ts=t0 + timedelta(seconds=180), node_id='n1', node_name='N1', gpu_index=0,
        severity='critical', event_type='high_temp', metric_name='temperature_c',
        metric_value=86.0, threshold=83.0, message='crit again', simulated=False,
    )
    assert ev4 is None


def test_hardware_unified_memory_avoids_duplicate_ram_and_vram_alert(db_session):
    now_utc = hardware_history.now()
    sample = hardware_history.record_hardware_sample(
        db_session,
        node_id='mac-1',
        node_name='Mac Studio',
        mode='host',
        recorded_at=now_utc,
        metrics={
            'cpu_percent': 30.0,
            'ram_percent': 95.0,
            'ram_used_gb': 95.0,
            'ram_total_gb': 100.0,
            'gpus': [
                {
                    'index': 0,
                    'name': 'Apple M3 Ultra',
                    'vendor': 'apple',
                    'unified_memory': True,
                    'memory_used_mb': 95000.0,
                    'memory_total_mb': 100000.0,
                }
            ],
        },
    )
    db_session.flush()
    assert sample is not None

    events = db_session.scalars(select(HardwareEvent).where(HardwareEvent.node_id == 'mac-1')).all()
    event_types = {ev.event_type for ev in events}
    assert 'vram_pressure' in event_types
    assert 'ram_pressure' not in event_types

    insights = hardware_history._build_hardware_insights(
        summary={
            'sample_count': 10,
            'observed_hours': 1.0,
            'health_score': 90,
            'thermal': {'max_c': None, 'p95_c': None, 'mean_c': None, 'hot_pct': 0.0},
            'vram': {'max_pct': 95.0, 'p95_pct': 94.0},
        },
        gpu_profiles=[{'gpu_index': 0, 'unified_memory': True, 'avg_util': None}],
        host_profiles=[{'node_id': 'mac-1', 'max_ram_pct': 95.0}],
        unacked_critical=0,
        unacked_warning=0,
    )
    insight_ids = {i['id'] for i in insights}
    assert 'hw_vram_pressure' in insight_ids
    assert 'hw_ram_high' not in insight_ids


def test_hardware_available_nodes_excludes_demo_and_prunes_samples(db_session, monkeypatch):
    monkeypatch.setenv('ENABLE_DEMO', 'true')
    now_utc = hardware_history.now()
    db_session.add(TariffSetting(id='default'))
    db_session.add_all([
        Node(id='demo-hw', name='Demo HW', mode='demo', maintenance=False, last_seen=now_utc, metrics={'simulated': True}),
        Node(id='real-hw', name='Real HW', mode='host', maintenance=False, last_seen=now_utc, metrics={'simulated': False}),
    ])
    for i in range(4):
        db_session.add(HardwareSample(
            node_id='real-hw', node_name='Real HW',
            recorded_at=now_utc - timedelta(days=400 + i),
            interval_s=4.0, cpu_percent=10.0, ram_percent=20.0, gpu_count=0, simulated=False,
        ))
    db_session.add(HardwareSample(
        node_id='demo-hist', node_name='Demo Hist',
        recorded_at=now_utc - timedelta(minutes=5),
        interval_s=4.0, cpu_percent=10.0, ram_percent=20.0, gpu_count=0, simulated=True,
    ))
    db_session.add(HardwareSample(
        node_id='real-hw', node_name='Real HW',
        recorded_at=now_utc - timedelta(minutes=5),
        interval_s=4.0, cpu_percent=10.0, ram_percent=20.0, gpu_count=0, simulated=False,
    ))
    db_session.commit()

    res = hardware_history.compute_hardware_analytics(db_session, range_key='24h', include_simulated=False)
    assert [n['id'] for n in res['available_nodes']] == ['real-hw']

    assert hardware_history.prune_old_hardware_samples(db_session, retention_days=0, limit=5000) == 0
    assert hardware_history.prune_old_hardware_samples(db_session, retention_days=365, limit=2) == 2
    assert hardware_history.prune_old_hardware_samples(db_session, retention_days=365, limit=2) == 2
    assert hardware_history.prune_old_hardware_samples(db_session, retention_days=365, limit=2) == 0
    assert len(db_session.scalars(select(HardwareSample)).all()) == 2


# ---------------------------------------------------------------------------
# 3. node_status.py (M10) & scheduler.py (H12, M7)
# ---------------------------------------------------------------------------

def test_compute_node_status_all_states_and_naive_utc():
    cutoff = datetime(2026, 12, 20, 12, 0, 0, tzinfo=timezone.utc)
    fresh_aware = cutoff + timedelta(seconds=5)
    fresh_naive = fresh_aware.replace(tzinfo=None)
    stale_naive = (cutoff - timedelta(seconds=1)).replace(tzinfo=None)

    assert node_status.compute_node_status(SimpleNamespace(last_seen=None), cutoff) == 'offline'
    assert node_status.compute_node_status(SimpleNamespace(last_seen=stale_naive), cutoff) == 'offline'

    # Direct host nodes (naive UTC last_seen)
    assert node_status.compute_node_status(
        SimpleNamespace(last_seen=fresh_naive, connection_host=None, maintenance=False, metrics={}),
        cutoff,
    ) == 'online'
    assert node_status.compute_node_status(
        SimpleNamespace(last_seen=fresh_naive, connection_host=None, maintenance=True, metrics={}),
        cutoff,
    ) == 'maintenance'

    # Remote / SSH / HTTP connection nodes
    assert node_status.compute_node_status(
        SimpleNamespace(last_seen=fresh_aware, connection_host='10.0.0.2', maintenance=False, metrics={}),
        cutoff,
    ) == 'offline'
    assert node_status.compute_node_status(
        SimpleNamespace(last_seen=fresh_aware, connection_host='10.0.0.2', maintenance=False, metrics={'ssh_online': True}),
        cutoff,
    ) == 'online'
    assert node_status.compute_node_status(
        SimpleNamespace(last_seen=fresh_aware, connection_host='10.0.0.2', maintenance=True, metrics={'ssh_online': True}),
        cutoff,
    ) == 'maintenance'
    for provider in ('lmstudio', 'ollama', 'comfyui', 'vllm', 'llamacpp', 'mlx'):
        assert node_status.compute_node_status(
            SimpleNamespace(
                last_seen=fresh_aware,
                connection_host='10.0.0.2',
                maintenance=False,
                metrics={provider: {'status': 'online'}},
            ),
            cutoff,
        ) == 'online'


def test_scheduler_get_or_create_policy_for_update(db_session):
    p1 = scheduler.get_or_create_policy(db_session, for_update=False)
    assert p1.id == 'default'
    p1.mode = 'fair_share'
    db_session.flush()

    p2 = scheduler.get_or_create_policy(db_session, for_update=True)
    assert p2.id == 'default'
    assert p2.mode == 'fair_share'
