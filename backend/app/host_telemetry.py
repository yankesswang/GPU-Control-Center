"""Hardware readings of a host, wherever they come from.

Agents report GPU, CPU and RAM in their heartbeat. Hosts managed over SSH have no agent of
their own: their readings arrive through the periodic SSH hardware scan and are kept in
``metrics['ssh_inventory']['hardware']``. Monitoring, energy and Prometheus read through
here so both kinds of host are measured the same way.
"""
from datetime import datetime, timedelta, timezone

# Older scans are not current readings; the SSH poller refreshes every few seconds.
MAX_SCAN_AGE = timedelta(seconds=60)
FIELDS = ('sensor_temps', 'gpus', 'cpu_percent', 'ram_percent', 'ram_total_gb', 'ram_used_gb', 'cpu_temp_c',
          'disk_percent', 'load_avg_1m', 'gpu_error', 'nvml_mismatch')


def host_telemetry(metrics, at=None):
    """Return metrics with hardware readings filled in from a fresh SSH scan, if needed."""
    if not isinstance(metrics, dict) or metrics.get('gpus') or metrics.get('cpu_percent') is not None:
        return metrics
    inventory = metrics.get('ssh_inventory')
    hardware = inventory.get('hardware') if isinstance(inventory, dict) else None
    if not isinstance(hardware, dict) or inventory.get('hardware_error'):
        return metrics
    try:
        scanned = datetime.fromisoformat(inventory.get('hardware_at') or inventory.get('at'))
    except (TypeError, ValueError):
        return metrics
    if scanned.tzinfo is None:
        scanned = scanned.replace(tzinfo=timezone.utc)
    if (at or datetime.now(timezone.utc)) - scanned > MAX_SCAN_AGE:
        return metrics
    merged = dict(metrics)
    for key in FIELDS:
        if hardware.get(key) is not None and merged.get(key) in (None, []):
            merged[key] = hardware[key]
    return merged
