from types import SimpleNamespace

from app import job_records


def test_summary_drops_bulky_fields(monkeypatch):
    big_messages = [{'role': 'user', 'content': 'x' * 5000}]
    full = {
        'id': 'j1', 'status': 'running',
        'parameters': {'messages': big_messages, 'prompt': 'p' * 1000, 'target_node_id': 'n1',
                       'model_action': 'load', 'load_config': {'ctx': 8192}},
        'runtime_state': {'text': 't' * 9000, 'phase': 'generating', 'tokens_generated': 12},
        'result': {'images': ['a', 'b'], 'embeddings': [[0.1] * 1000]},
    }
    monkeypatch.setattr(job_records, 'public_job_dict', lambda job: full)
    out = job_records.summary_job_dict(SimpleNamespace())
    assert out['parameters']['messages'] == [None]
    assert out['parameters']['prompt'].endswith('…') and len(out['parameters']['prompt']) == 241
    assert out['parameters']['target_node_id'] == 'n1'
    assert out['parameters']['load_config'] == {'ctx': 8192}
    assert out['runtime_state']['phase'] == 'generating'
    assert len(out['runtime_state']['text']) == 241
    assert out['result']['images'] == ['a', 'b']
    assert out['result']['embeddings'] == [None]
    assert out['summary'] is True
