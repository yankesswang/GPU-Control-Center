"""GPUs the user reserves for personal use: never placed on; whole-host jobs skip the host while any is kept."""
from app import db as app_db
from app.models import HardwareEvent
from sqlalchemy import select
from test_scheduler import (  # noqa: F401  (fixture re-export)
    claim_job,
    client,
    register_gpu_host,
    submit_llm,
)
from test_dkol_runtime import submit as submit_minimax

TWO_GPUS = [
    {'index': 0, 'uuid': 'GPU-first', 'name': 'RTX 4090', 'memory_used_mb': 1000,
     'memory_total_mb': 24576, 'utilization': 0, 'temperature_c': 40},
    {'index': 1, 'uuid': 'GPU-second', 'name': 'RTX 4090', 'memory_used_mb': 1000,
     'memory_total_mb': 24576, 'utilization': 0, 'temperature_c': 40},
]


def reserve(client, node_id, indices):
    res = client.patch(f'/api/nodes/{node_id}/reserved-gpus', json={'gpu_indices': indices})
    assert res.status_code == 200, res.text
    return res.json()


def test_reservation_is_saved_logged_and_survives_heartbeat(client):
    register_gpu_host(client, 'host', gpus_override=TWO_GPUS)
    assert reserve(client, 'host', [1, 1])['reserved_gpus'] == [1]
    register_gpu_host(client, 'host', gpus_override=TWO_GPUS)
    node = next(n for n in client.get('/api/nodes').json() if n['id'] == 'host')
    assert node['reserved_gpus'] == [1]
    with app_db.Session() as db:
        events = db.scalars(select(HardwareEvent).where(HardwareEvent.event_type == 'gpu_reservation_changed')).all()
    assert len(events) == 1
    assert client.patch('/api/nodes/host/reserved-gpus', json={'gpu_indices': [-1]}).status_code == 422


def test_whole_host_job_waits_while_a_gpu_is_reserved(client):
    register_gpu_host(client, 'host', gpus_override=TWO_GPUS)
    reserve(client, 'host', [1])
    job = submit_llm(client)
    assert claim_job(client, 'host') is None
    explain = client.get(f"/api/jobs/{job['id']}/explain").json()
    assert 'gpu_reserved' in explain['candidates'][0]['blockers']
    reserve(client, 'host', [])
    assert claim_job(client, 'host')['id'] == job['id']


def test_whole_host_job_routes_to_another_host(client):
    register_gpu_host(client, 'mine', gpus_override=TWO_GPUS)
    register_gpu_host(client, 'other')
    reserve(client, 'mine', [0])
    job = submit_llm(client)
    assert claim_job(client, 'mine') is None
    assert claim_job(client, 'other')['id'] == job['id']


def test_unload_still_runs_on_a_host_with_a_reserved_gpu(client):
    register_gpu_host(client, 'host', gpus_override=TWO_GPUS)
    reserve(client, 'host', [0])
    res = client.post('/api/nodes/host/model-actions', json={'model': 'ollama:qwen2.5:7b', 'action': 'unload'})
    assert res.status_code in (200, 201), res.text
    picked = claim_job(client, 'host')
    assert picked is not None and picked['parameters']['model_action'] == 'unload'


def test_gpu_pinned_job_skips_the_reserved_gpu(client):
    register_gpu_host(client, 'dual', models=['dkol:minimax'], gpus_override=TWO_GPUS,
                      extra_metrics={'ram_available_gb': 32.0})
    reserve(client, 'dual', [0])
    job_id = submit_minimax(client).json()['job_id']
    leased = claim_job(client, 'dual')
    assert leased['id'] == job_id and leased['assigned_gpu_index'] == 1


def test_gpu_pinned_job_waits_when_every_gpu_is_reserved(client):
    register_gpu_host(client, 'dual', models=['dkol:minimax'], gpus_override=TWO_GPUS,
                      extra_metrics={'ram_available_gb': 32.0})
    reserve(client, 'dual', [0, 1])
    job_id = submit_minimax(client).json()['job_id']
    assert claim_job(client, 'dual') is None
    assert client.get(f'/api/v1/jobs/{job_id}').json()['status'] == 'queued'
