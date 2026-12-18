"""Manual model loads on SSH-connected hosts forward the whole load_config."""
from app.agent import remote_manual_load_fields


def test_parallel_slots_and_kv_are_forwarded():
    fields = remote_manual_load_fields(
        {'context_length': 8192, 'parallel_slots': 8, 'kv_cache_quantization': 'q8_0'}
    )
    assert fields['parallel_slots'] == 8
    assert fields['kv_cache_quantization'] == 'q8_0'


def test_context_length_is_per_slot_like_a_local_load():
    # The remote llama-server's --ctx-size is shared by all slots (--kv-unified),
    # so 8 slots of 8k need a 64k total, matching local_runtime's ctx × slots.
    assert remote_manual_load_fields({'context_length': 8192, 'parallel_slots': 8})['context_length'] == 65536
    assert remote_manual_load_fields({'context_length': 8192})['context_length'] == 8192


def test_invalid_values_are_dropped_not_forwarded():
    fields = remote_manual_load_fields(
        {'context_length': True, 'parallel_slots': '4', 'kv_cache_quantization': 'q2_k'}
    )
    assert fields == {}


def test_slots_are_clamped_to_the_api_range():
    assert remote_manual_load_fields({'parallel_slots': 64})['parallel_slots'] == 16
    assert remote_manual_load_fields({'parallel_slots': 0})['parallel_slots'] == 1


def test_missing_config_sends_nothing_extra():
    assert remote_manual_load_fields(None) == {}
    assert remote_manual_load_fields({}) == {}


def test_remote_replica_context_is_per_slot_times_slots():
    from app.agent import instance_ctx_per_slot, replica_total_ctx
    # A 4-slot replica for 8k requests needs a 32k unified pool, not 8k shared four ways.
    assert replica_total_ctx(8192, 4) == 32768
    assert replica_total_ctx(8192, 0) == 8192
    assert replica_total_ctx(524288, 4) == 1_048_576
    assert instance_ctx_per_slot({'context_length': 32768, 'parallel_slots': 4}) == 8192
    assert instance_ctx_per_slot({'context_length': 32768}) == 32768
    assert instance_ctx_per_slot({'parallel_slots': 4}) is None
