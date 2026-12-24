"""Operator-installed Digital KOL runner. Callers cannot provide executables or filesystem paths."""
from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import tempfile
import threading
import time
import uuid

from .runtimes import ExecutionUncertain


def installation():
    root = Path(os.environ.get('DKOL_ROOT') or Path(__file__).resolve().parents[3] / 'digital_KOL').resolve()
    python = root / '.venv/bin/python'
    return root, python


def inventory():
    root, python = installation()
    if not python.is_file() or not (root / 'dkol/gcc_runner.py').is_file():
        return {'models': [], 'capabilities': []}
    result = subprocess.run([str(python), '-m', 'dkol.gcc_runner', 'probe'], cwd=root,
                            capture_output=True, text=True, timeout=30, check=True)
    data = json.loads(result.stdout.splitlines()[-1])
    return data


def output_files(result, data_root):
    """Only files under the trusted installation's data directory may become artifacts."""
    root = Path(data_root).resolve()
    files = {}
    def walk(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key in ('path', 'raw_path', 'image_path') and isinstance(item, str):
                    target = (root / item).resolve()
                    if not target.is_relative_to(root) or not target.is_file() or target.suffix.lower() != '.png':
                        raise RuntimeError('Digital KOL 回傳不合法或遺失的圖片檔案。')
                    files[item] = target
                else:
                    walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)
    walk(result)
    return files


def stop_execution(proc, unit):
    """Confirm both the systemd GPU service and the adapter exited before releasing the slot."""
    try:
        subprocess.run(['systemctl', '--user', 'stop', unit], capture_output=True, timeout=35)
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=40)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=10)
        state = subprocess.run(['systemctl', '--user', 'is-active', unit], capture_output=True, text=True, timeout=10)
        if state.stdout.strip() not in ('inactive', 'failed', 'unknown'):
            raise ExecutionUncertain('無法確認 Digital KOL 生圖服務已停止；保留 GCC 工作名額。')
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ExecutionUncertain('停止 Digital KOL 生圖時失去確認；保留 GCC 工作名額。') from exc


def gpu_device_env(job: dict) -> dict[str, str]:
    """Return CUDA device pinning env vars for a GPU-assigned job, preferring GPU UUID over index."""
    raw_uuid = job.get('assigned_gpu_uuid')
    if isinstance(raw_uuid, str) and raw_uuid.strip():
        return {'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'CUDA_VISIBLE_DEVICES': raw_uuid.strip()}
    raw_idx = job.get('assigned_gpu_index')
    if isinstance(raw_idx, int) and not isinstance(raw_idx, bool) and raw_idx >= 0:
        return {'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'CUDA_VISIBLE_DEVICES': str(raw_idx)}
    return {}


IMAGE_TIMEOUT_S = 1850
ASR_TIMEOUT_S = 4 * 3600


def task_type(job: dict) -> str:
    kind = (job.get('parameters') or {}).get('task_type') or 'dkol_image'
    if kind not in ('dkol_image', 'dkol_asr', 'dkol_tts'):
        raise RuntimeError(f'不支援的 Digital KOL 任務類型：{kind}')
    return kind


def execute(job, report, upload_artifact, *, stop=None):
    kind = task_type(job)
    asr = kind == 'dkol_asr'
    speech = kind == 'dkol_tts'
    if speech != (job['model'] == 'dkol:breezyvoice'):
        raise RuntimeError('BreezyVoice requires a speech task.')
    noun = '語音合成' if speech else '轉錄' if asr else '生圖'
    timeout_s = ASR_TIMEOUT_S if asr else IMAGE_TIMEOUT_S
    root, python = installation()
    info = inventory()
    required = [job['model'], *(job.get('parameters', {}).get('required_capabilities') or [])]
    if not set(required).issubset(info['capabilities']):
        raise RuntimeError(f'此主機的 Digital KOL ASR 能力已不可用，尚未啟動{noun}。' if asr
                           else '此主機的 Digital KOL 模型或 LoRA 已不可用，尚未啟動生圖。')
    job_id = str(uuid.UUID(job['id']))
    unit = f'dkol-gcc-{job_id}'
    params = job['parameters']
    assigned_gpu = job.get('assigned_gpu_index')
    gpu_tag = f'（GPU {assigned_gpu}）' if isinstance(assigned_gpu, int) and not isinstance(assigned_gpu, bool) else ''
    ack = report(status='running', runtime_state={'phase': 'starting', 'message': f'準備 Digital KOL runner{gpu_tag}', 'gpu_index': assigned_gpu},
                 message=f'GCC 已認領{noun}{gpu_tag}，準備啟動 Digital KOL runner。')
    if ack.get('status') == 'cancelling' or (stop and stop.is_set()):
        report(status='cancelled', message='尚未啟動 runner，已取消。')
        return
    with tempfile.TemporaryDirectory(prefix='gcc-dkol-') as folder:
        payload = Path(folder) / 'request.json'
        request = ({'task': 'tts.speech' if speech else 'asr.transcribe', 'capability': job['model'], 'params': params['dkol_params']} if asr or speech
                   else {'params': params['dkol_params'], 'reference_image': params.get('reference_image')})
        payload.write_text(json.dumps(request, ensure_ascii=False))
        payload.chmod(0o600)
        env = {k: v for k, v in os.environ.items() if k not in ('AGENT_TOKEN', 'DB_PASSWORD', 'MCP_API_KEY', 'EXTERNAL_API_KEY')}
        env['DKOL_GCC_JOB_ID'] = job_id
        env.update(gpu_device_env(job))
        proc = subprocess.Popen([str(python), '-m', 'dkol.gcc_runner', 'run', str(payload)], cwd=root, env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
        events = queue.Queue()
        def read_output():
            for line in proc.stdout:
                events.put(line)
        reader = threading.Thread(target=read_output, daemon=True)
        reader.start()
        result, error, cancelled, resource_wait = None, '', False, False
        state, progress = {'phase': 'loading', 'message': f'載入模型{gpu_tag}', 'gpu_index': assigned_gpu}, 0.0
        started, last_report = time.monotonic(), 0.0
        try:
            while proc.poll() is None or reader.is_alive() or not events.empty():
                try:
                    event = json.loads(events.get(timeout=.2))
                except (queue.Empty, ValueError):
                    event = {}
                if not isinstance(event, dict):
                    event = {}
                if event.get('type') == 'progress':
                    progress = max(progress, min(99, float(event['progress']) * 100))
                    state = {'phase': 'transcribing' if asr else 'generating', 'message': event['message'], 'gpu_index': assigned_gpu}
                elif event.get('type') == 'result':
                    result = event['result']
                elif event.get('type') == 'error':
                    error, cancelled = event.get('message', ''), bool(event.get('cancelled'))
                    resource_wait = event.get('resource_wait') is True
                if time.monotonic() - last_report >= 1:
                    ack = report(status='running', progress=progress, runtime_state=state)
                    last_report = time.monotonic()
                    if ack.get('status') == 'cancelling' or (stop and stop.is_set()):
                        cancelled = True
                        break
                if time.monotonic() - started > timeout_s:
                    raise RuntimeError(f'Digital KOL runner 超過 {timeout_s} 秒；已要求停止。')
        finally:
            stop_execution(proc, unit)
            proc.stdout.close()
            reader.join(timeout=2)
        if cancelled:
            report(status='cancelled', runtime_state={'phase': 'cancelled'}, message=f'已確認 Digital KOL runner 與{noun}服務停止。')
            return
        if resource_wait:
            report(status='resource_wait', message=error or f'{noun}資源不足，等待重新派送。')
            return
        if proc.returncode or not isinstance(result, dict):
            raise RuntimeError(error or f'Digital KOL runner 未回傳結果（exit {proc.returncode}）。')
        if speech:
            from .artifacts import MAX_ARTIFACT_BYTES
            wav = payload.with_suffix('.wav')
            if not wav.is_file() or wav.is_symlink() or wav.stat().st_size > MAX_ARTIFACT_BYTES:
                raise RuntimeError('BreezyVoice 音訊遺失或超過大小限制。')
            audio = upload_artifact(wav.read_bytes(), 'speech.wav', 'audio/wav')
            report(status='completed', progress=100, runtime_state={'phase': 'completed'},
                   message='語音已合成，BreezyVoice 程序已退出。',
                   result={'runtime': 'dkol', 'simulated': False, 'audio': audio})
            return
        if asr:
            transcript = result.get('transcript')
            if not isinstance(transcript, dict):
                raise RuntimeError('Digital KOL runner 未回傳轉錄結果（缺少 transcript）。')
            report(status='completed', progress=100, runtime_state={'phase': 'completed', 'message': '轉錄完成'},
                   message='Digital KOL 轉錄完成。',
                   result={'runtime': 'dkol', 'simulated': False, 'transcript': transcript})
            return
        report(status='running', progress=99, runtime_state={'phase': 'uploading', 'message': '回傳生成圖片'})
        files = {name: upload_artifact(target.read_bytes(), target.name, 'image/png')
                 for name, target in output_files(result, info['data_root']).items()}
        report(status='completed', progress=100, runtime_state={'phase': 'completed', 'message': '圖片已生成並回傳'},
               message='Digital KOL 真實生圖完成，圖片已保存為 GCC artifacts。',
               result={'runtime': 'dkol', 'simulated': False, 'generation': result, 'files': files,
                       'images': [files[x['path']] for x in result.get('images', []) + result.get('baseline', [])],
                       'seed': result.get('seed'), 'total_duration_ms': float(result.get('seconds') or 0) * 1000})
