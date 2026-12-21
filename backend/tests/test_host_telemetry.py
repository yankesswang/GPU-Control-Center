from datetime import datetime, timedelta, timezone

from app.host_telemetry import host_telemetry

NOW = datetime(2026, 12, 20, 10, 0, tzinfo=timezone.utc)
GPU = {'index': 0, 'name': 'RTX 4090', 'power_w': 110.5, 'memory_used_mb': 4020, 'memory_total_mb': 16376}


def ssh_host(age=timedelta(seconds=5), error=None):
    return {'remote': True, 'ssh_inventory': {
        'hardware_at': (NOW - age).isoformat(), 'hardware_error': error,
        'hardware': {'cpu': 'i9', 'cpu_percent': 12.5, 'ram_percent': 40.0, 'ram_total_gb': 62.5, 'gpus': [GPU]}}}


def test_ssh_scan_fills_missing_hardware():
    merged = host_telemetry(ssh_host(), NOW)
    assert merged['gpus'] == [GPU]
    assert (merged['cpu_percent'], merged['ram_percent'], merged['ram_total_gb']) == (12.5, 40.0, 62.5)


def test_agent_readings_win_and_stale_or_failed_scans_are_ignored():
    agent = {'gpus': [dict(GPU, power_w=50)], 'cpu_percent': 3}
    assert host_telemetry(agent, NOW) is agent
    for metrics in (ssh_host(age=timedelta(minutes=5)), ssh_host(error='ssh failed'), {'remote': True}):
        assert 'gpus' not in host_telemetry(metrics, NOW)
