"""Integration and unit tests for electricity telemetry recording, tariff engine, and analytics."""
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from app import db as app_db
from app import main
from app.db import Base, engine
from app.energy import rate_at_timestamp, tiered_incremental_cost
from app.models import Job, PowerSample, TariffSetting

AUTH = {'X-Agent-Token': 'integration-test-token'}


@pytest.fixture
def client(monkeypatch):
    schema = 'test_' + uuid4().hex
    with engine.begin() as conn:
        conn.execute(text(f'CREATE SCHEMA {schema}'))
    test_engine = create_engine(engine.url, connect_args={'options': f'-csearch_path={schema}'})
    Base.metadata.create_all(test_engine)
    monkeypatch.setattr(app_db, 'Session', sessionmaker(test_engine, expire_on_commit=False))
    monkeypatch.setattr(app_db, 'engine', test_engine)
    monkeypatch.setenv('ENABLE_REMOTE_WORKERS', 'false')
    monkeypatch.setenv('AGENT_TOKEN', 'integration-test-token')
    monkeypatch.setenv('ENABLE_DEMO', 'true')
    with TestClient(main.app) as c:
        yield c
    test_engine.dispose()
    with engine.begin() as conn:
        conn.execute(text(f'DROP SCHEMA {schema} CASCADE'))


def test_tou_rate_schedule_taiwan():
    tariff = TariffSetting(
        id='default',
        currency='TWD',
        tariff_mode='tou_tw',
        flat_rate=3.85,
        peak_rate=5.06,
        off_peak_rate=2.06,
        non_summer_peak_rate=4.86,
        non_summer_off_peak_rate=1.99,
        peak_start_hour=9,
        peak_end_hour=24,
        weekend_off_peak=True,
        summer_months=[6, 7, 8, 9],
        timezone_offset_hours=8.0,
    )
    # Summer weekday 14:00 UTC+8 -> 06:00 UTC (2026-07-15 is Wednesday)
    rate, tier, is_summer = rate_at_timestamp(datetime(2026, 7, 15, 6, 0, tzinfo=timezone.utc), tariff)
    assert (rate, tier, is_summer) == (5.06, 'peak', True)

    # Summer weekday 03:00 UTC+8 -> 19:00 UTC prev day
    rate, tier, is_summer = rate_at_timestamp(datetime(2026, 7, 14, 19, 0, tzinfo=timezone.utc), tariff)
    assert (rate, tier, is_summer) == (2.06, 'off_peak', True)

    # Summer Saturday 14:00 UTC+8 -> weekend off-peak (2026-07-18 is Saturday)
    rate, tier, is_summer = rate_at_timestamp(datetime(2026, 7, 18, 6, 0, tzinfo=timezone.utc), tariff)
    assert (rate, tier, is_summer) == (2.06, 'off_peak', True)

    # Non-summer weekday 14:00 UTC+8 (2026-11-27 is Friday)
    rate, tier, is_summer = rate_at_timestamp(datetime(2026, 11, 27, 6, 0, tzinfo=timezone.utc), tariff)
    assert (rate, tier, is_summer) == (4.86, 'peak', False)

    # Flat mode
    tariff.tariff_mode = 'flat'
    rate, tier, _ = rate_at_timestamp(datetime(2026, 7, 15, 6, 0, tzinfo=timezone.utc), tariff)
    assert (rate, tier) == (3.85, 'flat')


def test_heartbeat_records_power_and_analytics_excludes_demo_by_default(client):
    # Real host heartbeat with 2 GPUs
    r1 = client.put('/api/agent/nodes/gpu-box', headers=AUTH, json={
        'name': 'GPU Box',
        'mode': 'host',
        'capabilities': ['ollama:llama3'],
        'metrics': {
            'simulated': False,
            'gpus': [
                {'index': 0, 'name': 'RTX 4090', 'utilization': 88, 'memory_used_mb': 18000, 'memory_total_mb': 24576, 'temperature_c': 68, 'power_w': 320.0},
                {'index': 1, 'name': 'RTX 4090', 'utilization': 2, 'memory_used_mb': 1024, 'memory_total_mb': 24576, 'temperature_c': 36, 'power_w': 20.0},
            ],
        },
    })
    assert r1.status_code == 200

    # Demo node heartbeat (simulated)
    r2 = client.put('/api/agent/nodes/demo-01', headers=AUTH, json={
        'name': 'Demo Node',
        'mode': 'demo',
        'capabilities': ['demo.progress'],
        'metrics': {
            'simulated': True,
            'gpus': [{'index': 0, 'name': 'Demo GPU', 'utilization': 35, 'power_w': 90.0}],
        },
    })
    assert r2.status_code == 200

    # Default analytics excludes simulated samples
    res = client.get('/api/energy/analytics?range=24h')
    assert res.status_code == 200
    body = res.json()
    assert body['summary']['sample_count'] == 1
    assert body['summary']['has_simulated'] is False
    assert body['live']['gpu_power_w'] == pytest.approx(340.0, abs=0.1)
    assert len(body['gpu_breakdown']) == 2
    assert len(body['heatmap']['days']) == 7
    assert len(body['heatmap']['days'][0]['hours']) == 24
    # GPU 1 had 2% utilization -> classified as 100% idle
    gpu1 = next(g for g in body['gpu_breakdown'] if g['gpu_index'] == 1)
    assert gpu1['idle_pct'] == 100.0

    # Opt-in simulated includes demo sample
    res_sim = client.get('/api/energy/analytics?range=24h&include_simulated=true')
    assert res_sim.status_code == 200
    assert res_sim.json()['summary']['sample_count'] == 2
    assert res_sim.json()['summary']['has_simulated'] is True


def test_tariff_update_and_bill_ledger_reconciliation_and_csv(client):
    # Update tariff settings
    put_tariff = client.put('/api/energy/tariff', json={
        'currency': 'TWD',
        'tariff_mode': 'flat',
        'flat_rate': 4.0,
        'peak_rate': 5.2,
        'off_peak_rate': 2.1,
        'non_summer_peak_rate': 4.9,
        'non_summer_off_peak_rate': 2.0,
        'peak_start_hour': 9,
        'peak_end_hour': 24,
        'weekend_off_peak': True,
        'summer_months': [6, 7, 8, 9],
        'timezone_offset_hours': 8.0,
        'pue_factor': 1.1,
        'base_host_watts': 100.0,
        'co2_kg_per_kwh': 0.5,
        'monthly_budget': 2500.0,
    })
    assert put_tariff.status_code == 200
    assert put_tariff.json()['flat_rate'] == 4.0

    # Validation check
    assert client.put('/api/energy/tariff', json={'pue_factor': 0.5}).status_code == 422

    # Insert 1 hour of deterministic synthetic telemetry (400W GPU + 100W base = 500W * 1.1 PUE = 550W -> 0.55 kWh -> NT$ 2.20)
    base_ts = datetime(2026, 11, 20, 4, 0, tzinfo=timezone.utc)
    with app_db.Session.begin() as db:
        for i in range(12):
            db.add(PowerSample(
                node_id='trx50',
                node_name='TRX50',
                recorded_at=base_ts + timedelta(minutes=i * 5),
                interval_s=300.0,
                gpu_power_w=400.0,
                gpu_count=2,
                avg_utilization=75.0,
                avg_temperature_c=64.0,
                per_gpu=[
                    {'index': 0, 'name': 'RTX 4090', 'power_w': 350.0, 'utilization': 95.0, 'temperature_c': 70.0},
                    {'index': 1, 'name': 'RTX 4090', 'power_w': 50.0, 'utilization': 55.0, 'temperature_c': 58.0},
                ],
                active_model='lmstudio:qwen3-32b',
                simulated=False,
            ))

    # Create two electricity bills (older + newer covering 2026-11-20)
    b1 = client.post('/api/energy/bills', json={
        'billing_date': '2026-10-31',
        'period_start': '2026-10-01',
        'period_end': '2026-10-31',
        'label': '2026年10月電費帳單',
        'category': 'utility_bill',
        'kwh': 200.0,
        'cost': 800.0,
        'currency': 'TWD',
    })
    assert b1.status_code == 201

    b2 = client.post('/api/energy/bills', json={
        'billing_date': '2026-11-30',
        'period_start': '2026-11-01',
        'period_end': '2026-11-30',
        'label': '2026年11月電費帳單',
        'category': 'utility_bill',
        'node_id': 'trx50',
        'kwh': 10.0,
        'cost': 1000.0,
        'currency': 'TWD',
        'peak_kwh': 6.0,
        'off_peak_kwh': 4.0,
        'notes': 'GPU workstation meter',
    })
    assert b2.status_code == 201
    bill2_id = b2.json()['id']

    # Invalid bill date order rejected
    bad_bill = client.post('/api/energy/bills', json={
        'billing_date': '2026-11-30',
        'period_start': '2026-11-20',
        'period_end': '2026-11-10',
        'label': 'Invalid',
        'kwh': 10.0,
        'cost': 50.0,
    })
    assert bad_bill.status_code == 422

    # Check full analytics & reconciliation
    analytics = client.get('/api/energy/analytics?range=all').json()
    assert analytics['summary']['total_kwh'] == pytest.approx(0.55, abs=0.002)
    assert analytics['summary']['total_cost'] == pytest.approx(2.20, abs=0.01)
    assert analytics['summary']['stats']['mean_w'] == pytest.approx(550.0, abs=0.1)
    assert analytics['summary']['stats']['load_factor'] == pytest.approx(1.0, abs=0.01)
    assert analytics['bill_analytics']['count'] == 2
    assert analytics['bill_analytics']['mom_cost_change_pct'] == pytest.approx(25.0, abs=0.1)
    nov_bill = next(b for b in analytics['bill_analytics']['bills'] if b['id'] == bill2_id)
    assert nov_bill['telemetry_kwh'] == pytest.approx(0.55, abs=0.01)
    assert nov_bill['gpu_share_pct'] == pytest.approx(5.5, abs=0.2)

    # Update bill
    upd = client.put(f'/api/energy/bills/{bill2_id}', json={
        'billing_date': '2026-11-30',
        'period_start': '2026-11-01',
        'period_end': '2026-11-30',
        'label': '2026年11月台電帳單 (修正)',
        'category': 'smart_plug',
        'kwh': 11.0,
        'cost': 1100.0,
        'currency': 'TWD',
    })
    assert upd.status_code == 200
    assert upd.json()['label'] == '2026年11月台電帳單 (修正)'

    # CSV exports
    for target in ('timeseries', 'bills', 'gpu'):
        csv_res = client.get(f'/api/energy/export?target={target}&range=all')
        assert csv_res.status_code == 200
        assert 'text/csv' in csv_res.headers['content-type']
        assert csv_res.content.startswith(b'\xef\xbb\xbf')  # UTF-8 BOM

    # Delete bill
    assert client.delete(f'/api/energy/bills/{bill2_id}').status_code == 200
    assert client.delete(f'/api/energy/bills/{bill2_id}').status_code == 404


def test_tiered_progressive_pricing_and_baseline_and_bimonthly(client):
    # Unit math check: 120 kWh @ 2.0, next 180 kWh (up to 300) @ 3.0, >300 @ 5.0
    tariff = TariffSetting(
        id='default',
        currency='TWD',
        tariff_mode='tiered',
        use_seasonal_rates=True,
        summer_months=[6, 7, 8, 9],
        billing_cycle_months=1,
        tiered_baseline_kwh=0.0,
        tiered_rates=[
            {'up_to_kwh': 120, 'rate': 2.0, 'non_summer_rate': 1.5},
            {'up_to_kwh': 300, 'rate': 3.0, 'non_summer_rate': 2.5},
            {'up_to_kwh': None, 'rate': 5.0, 'non_summer_rate': 4.0},
        ],
        timezone_offset_hours=8.0,
    )
    # 200 kWh starting from 0 in summer: 120*2.0 + 80*3.0 = 480.0 (ends in tier 2)
    cost, eff_rate, tier_idx = tiered_incremental_cost(0.0, 200.0, tariff, is_summer=True, cycle_scale=1.0)
    assert cost == pytest.approx(480.0, abs=1e-6)
    assert eff_rate == pytest.approx(2.4, abs=1e-6)
    assert tier_idx == 2

    # Bi-monthly (cycle_scale=2.0): first tier cap doubles to 240 kWh -> 200 kWh all in tier 1 (non-summer 1.5)
    cost_bm, _, tier_bm = tiered_incremental_cost(0.0, 200.0, tariff, is_summer=False, cycle_scale=2.0)
    assert cost_bm == pytest.approx(300.0, abs=1e-6)
    assert tier_bm == 1

    # API integration: apply tiered tariff with 100 kWh baseline (so 50 kWh crosses 120 boundary: 20 @ 2.0 + 30 @ 3.0 = 130)
    put_res = client.put('/api/energy/tariff', json={
        'currency': 'TWD',
        'tariff_mode': 'tiered',
        'use_seasonal_rates': True,
        'summer_months': [6, 7, 8, 9],
        'billing_cycle_months': 1,
        'tiered_baseline_kwh': 100.0,
        'tiered_rates': [
            {'up_to_kwh': 120, 'rate': 2.0, 'non_summer_rate': 1.5},
            {'up_to_kwh': 300, 'rate': 3.0, 'non_summer_rate': 2.5},
            {'up_to_kwh': None, 'rate': 5.0, 'non_summer_rate': 4.0},
        ],
        'fixed_monthly_charge': 0.0,
        'tax_rate_pct': 0.0,
        'pue_factor': 1.0,
        'base_host_watts': 0.0,
        'timezone_offset_hours': 8.0,
    })
    assert put_res.status_code == 200
    assert put_res.json()['tariff_mode'] == 'tiered'

    # Insert 50 kWh of summer telemetry (2026-07-15): 50 hours of 1000W = 50 kWh
    base_ts = datetime(2026, 7, 15, 0, 0, tzinfo=timezone.utc)
    with app_db.Session.begin() as db:
        for i in range(50):
            db.add(PowerSample(
                node_id='rig-1',
                node_name='Rig 1',
                recorded_at=base_ts + timedelta(hours=i),
                interval_s=3600.0,
                gpu_power_w=1000.0,
                gpu_count=1,
                per_gpu=[{'index': 0, 'name': 'RTX 5090', 'power_w': 1000.0}],
                simulated=False,
            ))

    analytics = client.get('/api/energy/analytics?range=all').json()
    assert analytics['summary']['total_kwh'] == pytest.approx(50.0, abs=0.01)
    assert analytics['summary']['total_cost'] == pytest.approx(130.0, abs=0.05)
    assert analytics['timeseries'][0]['tariff_tier'] == 'tiered'


def test_tou_3tier_multi_window_and_seasonal_schedules(client):
    res = client.put('/api/energy/tariff', json={'apply_preset': 'tw_tou_3tier'})
    assert res.status_code == 200
    body = res.json()
    assert body['tariff_mode'] == 'tou_3tier'
    assert body['currency'] == 'TWD'

    with app_db.Session.begin() as db:
        tariff = db.get(TariffSetting, 'default')
        # Summer Wednesday 18:00 UTC+8 (10:00 UTC) -> peak (7.01)
        rate, tier, is_summer = rate_at_timestamp(datetime(2026, 7, 15, 10, 0, tzinfo=timezone.utc), tariff)
        assert (rate, tier, is_summer) == (7.01, 'peak', True)

        # Summer Wednesday 11:00 UTC+8 (03:00 UTC) -> mid_peak (4.46)
        rate, tier, is_summer = rate_at_timestamp(datetime(2026, 7, 15, 3, 0, tzinfo=timezone.utc), tariff)
        assert (rate, tier, is_summer) == (4.46, 'mid_peak', True)

        # Summer Saturday 14:00 UTC+8 (06:00 UTC) -> mid_peak (4.46)
        rate, tier, is_summer = rate_at_timestamp(datetime(2026, 7, 18, 6, 0, tzinfo=timezone.utc), tariff)
        assert (rate, tier, is_summer) == (4.46, 'mid_peak', True)

        # Summer Sunday 14:00 UTC+8 (06:00 UTC) -> off_peak (1.96)
        rate, tier, is_summer = rate_at_timestamp(datetime(2026, 7, 19, 6, 0, tzinfo=timezone.utc), tariff)
        assert (rate, tier, is_summer) == (1.96, 'off_peak', True)

        # Non-summer Wednesday 18:00 UTC+8 (2026-11-18 10:00 UTC) -> non_summer_tou_schedule mid_peak (4.06)
        rate, tier, is_summer = rate_at_timestamp(datetime(2026, 11, 18, 10, 0, tzinfo=timezone.utc), tariff)
        assert (rate, tier, is_summer) == (4.06, 'mid_peak', False)

        # Non-summer Wednesday 12:00 UTC+8 (2026-11-18 04:00 UTC) -> off_peak gap between 11 and 14 (1.89)
        rate, tier, is_summer = rate_at_timestamp(datetime(2026, 11, 18, 4, 0, tzinfo=timezone.utc), tariff)
        assert (rate, tier, is_summer) == (1.89, 'off_peak', False)


def test_fixed_charge_tax_custom_currency_presets_and_env_defaults(client, monkeypatch):
    # List presets endpoint
    presets_res = client.get('/api/energy/presets')
    assert presets_res.status_code == 200
    preset_ids = {p['id'] for p in presets_res.json()['presets']}
    assert {'tw_tiered', 'tw_tou_2tier', 'tw_tou_3tier', 'us_flat', 'eu_flat', 'uk_tou', 'jp_tiered'}.issubset(preset_ids)

    # Custom ISO-4217 currency + fixed monthly charge + 10% tax
    put_res = client.put('/api/energy/tariff', json={
        'currency': 'gbp',
        'tariff_mode': 'flat',
        'flat_rate': 0.20,
        'fixed_monthly_charge': 30.0,  # 1.0/day -> 0.04167/hr; for 24h -> 1.0 pre-tax
        'tax_rate_pct': 10.0,
        'pue_factor': 1.0,
        'base_host_watts': 0.0,
    })
    assert put_res.status_code == 200
    assert put_res.json()['currency'] == 'GBP'

    # Invalid currency rejected
    assert client.put('/api/energy/tariff', json={'currency': '12A'}).status_code == 422

    # Insert 24h of 1000W = 24 kWh -> base energy = 4.80, prorated fixed (24h/720h * 30) = 1.00,
    # subtotal = 5.80, tax 10% = 0.58, total = 6.38
    base_ts = datetime(2026, 11, 20, 0, 0, tzinfo=timezone.utc)
    with app_db.Session.begin() as db:
        for i in range(24):
            db.add(PowerSample(
                node_id='uk-rig',
                node_name='UK Rig',
                recorded_at=base_ts + timedelta(hours=i),
                interval_s=3600.0,
                gpu_power_w=1000.0,
                gpu_count=1,
                per_gpu=[{'index': 0, 'name': 'RTX 4090', 'power_w': 1000.0}],
                simulated=False,
            ))

    analytics = client.get('/api/energy/analytics?range=all').json()
    summary = analytics['summary']
    assert summary['base_energy_cost'] == pytest.approx(4.80, abs=0.01)
    assert summary['fixed_charge_cost'] == pytest.approx(1.10, abs=0.01)
    assert summary['tax_cost'] == pytest.approx(0.58, abs=0.01)
    assert summary['total_cost'] == pytest.approx(6.38, abs=0.01)
    # 30-day forecast: 24 kWh/day * 30 = 720 kWh -> 144 energy + 30 fixed = 174 * 1.1 = 191.40
    assert summary['forecast']['projected_30d_cost'] == pytest.approx(191.40, abs=0.1)

    # Test .env default seeding when tariff row does not yet exist
    with app_db.Session.begin() as db:
        db.execute(text("DELETE FROM tariff_settings WHERE id = 'default'"))
    monkeypatch.setenv('TARIFF_PRESET', 'eu_flat')
    monkeypatch.setenv('TARIFF_CURRENCY', 'CHF')
    monkeypatch.setenv('TARIFF_FLAT_RATE', '0.28')
    monkeypatch.setenv('TARIFF_TAX_RATE_PCT', '8.1')

    seeded = client.get('/api/energy/tariff').json()
    assert seeded['tariff_mode'] == 'flat'
    assert seeded['currency'] == 'CHF'
    assert seeded['flat_rate'] == pytest.approx(0.28)
    assert seeded['tax_rate_pct'] == pytest.approx(8.1)
    assert seeded['fixed_monthly_charge'] == pytest.approx(12.5)  # inherited from eu_flat preset


def test_cloud_savings_roi_analytics(client):
    assert client.put('/api/agent/nodes/roi-node', headers=AUTH, json={
        'name': 'ROI Rig',
        'mode': 'host',
        'capabilities': ['ollama:qwen3:14b', 'comfyui:flux'],
        'metrics': {'simulated': False, 'gpus': []},
    }).status_code == 200
    client.put('/api/energy/tariff', json={
        'currency': 'USD',
        'tariff_mode': 'flat',
        'flat_rate': 0.20,
        'fixed_monthly_charge': 0.0,
        'tax_rate_pct': 0.0,
        'pue_factor': 1.0,
        'base_host_watts': 0.0,
        'cloud_ref_preset': 'custom',
        'cloud_ref_input_usd_per_1m': 2.5,
        'cloud_ref_output_usd_per_1m': 10.0,
        'cloud_ref_embed_usd_per_1m': 0.13,
        'cloud_ref_image_usd_each': 0.04,
    })

    # 1 hour @ 500W = 0.5 kWh -> $0.10 electricity
    ts = datetime.now(timezone.utc) - timedelta(minutes=10)
    with app_db.Session.begin() as db:
        db.add(PowerSample(
            node_id='roi-node',
            node_name='ROI Rig',
            recorded_at=ts,
            interval_s=3600.0,
            gpu_power_w=500.0,
            gpu_count=1,
            per_gpu=[{'index': 0, 'name': 'RTX 4090', 'power_w': 500.0}],
            simulated=False,
        ))
        # Completed LLM job: 200k input ($0.50) + 100k output ($1.00) = $1.50
        db.add(Job(
            name='LLM run',
            source='api',
            model='ollama:qwen3:14b',
            status='completed',
            node_id='roi-node',
            parameters={'task_type': 'text_generate', 'prompt': 'hi'},
            result={'text': 'ok', 'prompt_tokens': 200_000, 'completion_tokens': 100_000, 'simulated': False},
            finished_at=ts,
        ))
        # Completed ComfyUI job: 5 images * $0.04 = $0.20
        db.add(Job(
            name='Image run',
            source='api',
            model='comfyui:flux',
            status='completed',
            node_id='roi-node',
            parameters={'task_type': 'image_generate'},
            result={'images': [{'filename': f'{i}.png'} for i in range(5)], 'simulated': False},
            finished_at=ts,
        ))
        # Maintenance model_action job must be excluded
        db.add(Job(
            name='Load model',
            source='ui',
            model='ollama:qwen3:14b',
            status='completed',
            node_id='roi-node',
            parameters={'model_action': 'load'},
            result={'loaded': True},
            finished_at=ts,
        ))

    analytics = client.get('/api/energy/analytics?range=24h').json()
    cs = analytics['cloud_savings']
    assert cs['currency'] == 'USD'
    assert cs['total_workloads'] == 2
    assert cs['llm_jobs'] == 1
    assert cs['image_jobs'] == 1
    assert cs['images_generated'] == 5
    assert cs['cloud_equivalent_usd'] == pytest.approx(1.70, abs=0.001)
    assert cs['electricity_cost'] == pytest.approx(0.10, abs=0.005)
    assert cs['net_savings'] == pytest.approx(1.60, abs=0.01)
    assert cs['roi_multiple'] == pytest.approx(17.0, abs=0.2)
    assert cs['estimated'] is True
    assert cs['reference_preset'] == 'custom'
    assert cs['fx_rate_auto'] is True


def test_cloud_reference_preset_fills_rates_and_custom_edit_is_labelled(client):
    presets = client.get('/api/energy/presets').json()['cloud_presets']
    flash = next(p for p in presets if p['id'] == 'google_flash')
    assert flash['checked']

    saved = client.put('/api/energy/tariff', json={'cloud_ref_preset': 'google_flash'}).json()
    assert saved['cloud_ref_output_usd_per_1m'] == flash['output_usd_per_1m']
    assert saved['cloud_ref_image_usd_each'] == flash['image_usd_each']
    cs = client.get('/api/energy/analytics?range=24h').json()['cloud_savings']
    assert cs['reference_preset'] == 'google_flash'
    assert cs['reference_rates_usd']['llm_input_per_1m'] == flash['input_usd_per_1m']

    # Changing one rate under a preset name reports custom rates, never the preset's name.
    client.put('/api/energy/tariff', json={'cloud_ref_output_usd_per_1m': 99.0, 'cloud_ref_fx_rate': 30.5})
    cs = client.get('/api/energy/analytics?range=24h').json()['cloud_savings']
    assert cs['reference_preset'] == 'custom'
    assert cs['reference_rates_usd']['llm_output_per_1m'] == 99.0
    assert cs['fx_rate_per_usd'] == 30.5
    assert cs['fx_rate_auto'] is False

    assert client.put('/api/energy/tariff', json={'cloud_ref_preset': 'nope'}).status_code == 422
    assert client.put('/api/energy/tariff', json={'cloud_ref_image_usd_each': -1}).status_code == 422
