import subprocess

from app import linux_apps


def test_driver_identity_when_nvml_fails(tmp_path, monkeypatch):
    info = tmp_path / '0000:01:00.0' / 'information'
    info.parent.mkdir()
    info.write_text('Model: \t NVIDIA GeForce RTX 4090 Laptop GPU\n')
    read_driver = linux_apps.driver_gpus
    monkeypatch.setattr(linux_apps, 'driver_gpus', lambda: read_driver(tmp_path))

    def mismatch(*args, **kwargs):
        raise subprocess.CalledProcessError(1, 'nvidia-smi', output='Failed to initialize NVML: Driver/library version mismatch')

    monkeypatch.setattr(subprocess, 'check_output', mismatch)
    sample = linux_apps.hardware()
    assert sample['nvml_mismatch']
    assert sample['gpu_error'] == 'Failed to initialize NVML: Driver/library version mismatch'
    assert sample['gpus'] == [
        {'index': 0, 'name': 'NVIDIA GeForce RTX 4090 Laptop GPU', 'vendor': 'nvidia'}
    ]


def test_hardware_captures_generic_nvidia_smi_error(tmp_path, monkeypatch):
    monkeypatch.setattr(linux_apps, 'driver_gpus', lambda: [])

    def failed(*args, **kwargs):
        raise subprocess.CalledProcessError(
            9,
            'nvidia-smi',
            stderr="NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.\nMake sure the latest driver is installed.",
        )

    monkeypatch.setattr(subprocess, 'check_output', failed)
    sample = linux_apps.hardware()
    assert not sample.get('nvml_mismatch')
    assert sample['gpu_error'] == "NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver."
    assert sample['gpus'] == []


def test_hardware_captures_timeout_error(monkeypatch):
    monkeypatch.setattr(linux_apps, 'driver_gpus', lambda: [])

    def timed_out(*args, **kwargs):
        raise subprocess.TimeoutExpired('nvidia-smi', 3)

    monkeypatch.setattr(subprocess, 'check_output', timed_out)
    sample = linux_apps.hardware()
    assert sample['gpu_error'] == 'nvidia-smi timed out'
    assert sample['gpus'] == []
