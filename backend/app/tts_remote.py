"""BreezyVoice on remote hosts that run scripts/tts_service.py. Used by the remote worker only."""
from __future__ import annotations

import hashlib
import hmac
import os
import time

import httpx

from .runtimes import ExecutionUncertain

MODEL = 'dkol:breezyvoice'
TIMEOUT_S = 1850
CATALOG_ENTRY = {'id': MODEL, 'name': 'BreezyVoice 300M', 'runtime': 'dkol', 'runtime_model': 'breezyvoice',
                 'model_type': 'tts', 'capability': MODEL}


def service_token(node_id: str) -> str:
    """Derived from AGENT_TOKEN so no extra secret has to be stored on the central host."""
    secret = os.environ.get('AGENT_TOKEN', '')
    return hmac.new(secret.encode(), b'gcc-tts:' + node_id.encode(), hashlib.sha256).hexdigest()


def service_url(node_id: str) -> str | None:
    """GCC_TTS_HOSTS is a comma-separated list of node_id=url."""
    for item in os.environ.get('GCC_TTS_HOSTS', '').split(','):
        name, _, url = item.strip().partition('=')
        if name == node_id and url:
            return url.rstrip('/')
    return None


def _client(node_id: str, url: str, timeout: float) -> httpx.Client:
    return httpx.Client(base_url=url, headers={'Authorization': f'Bearer {service_token(node_id)}'},
                        timeout=timeout, trust_env=False)


def available(node_id: str) -> bool:
    url = service_url(node_id)
    if not url:
        return False
    try:
        with _client(node_id, url, 2) as client:
            return client.get('/health').raise_for_status().json().get('ready') is True
    except (httpx.HTTPError, ValueError, AttributeError):
        return False


def execute(node_id: str, job: dict, report, upload_artifact, *, stop=None):
    url = service_url(node_id)
    gpu = job.get('assigned_gpu_uuid') or job.get('assigned_gpu_index')
    params = job.get('parameters') or {}
    if not url or gpu is None or params.get('task_type') != 'dkol_tts':
        raise RuntimeError('此主機無法執行 BreezyVoice 語音合成。')
    index = job.get('assigned_gpu_index')
    state = {'phase': 'generating', 'message': f'遠端 BreezyVoice 合成中（GPU {index}）', 'gpu_index': index}
    ack = report(status='running', runtime_state=state, message=f'GCC 已認領語音合成（GPU {index}）。')
    if ack.get('status') == 'cancelling' or (stop and stop.is_set()):
        report(status='cancelled', message='尚未啟動，已取消。')
        return
    path = f'/jobs/{job["id"]}'
    with _client(node_id, url, 30) as client:
        audio, failure, cancelled, launched = None, '', False, True
        client_reached = False
        try:
            response = client.post('/jobs', json={'id': job['id'], 'gpu': str(gpu), 'params': params['dkol_params']})
            client_reached = True
            if response.status_code != 202:
                launched = False  # The service answered and started nothing.
                failure = f'遠端 BreezyVoice 拒絕工作（HTTP {response.status_code}）。'
            started = time.monotonic()
            while not failure:
                status = client.get(path).raise_for_status().json()
                if status['state'] == 'done':
                    audio = client.get(path + '/audio').raise_for_status().content
                    break
                if status['state'] == 'failed':
                    failure = f'BreezyVoice 失敗：{status.get("error", "")}'
                    break
                ack = report(status='running', progress=5, runtime_state=state)
                if ack.get('status') == 'cancelling' or (stop and stop.is_set()):
                    cancelled = True
                    break
                if time.monotonic() - started > TIMEOUT_S:
                    failure = f'BreezyVoice 超過 {TIMEOUT_S} 秒。'
                    break
                time.sleep(1)
        except httpx.ConnectError as exc:
            if audio is None and not client_reached:
                launched = False  # The request never left, so nothing runs there.
            failure = f'與遠端 BreezyVoice 通訊失敗：{type(exc).__name__}'
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            failure = f'與遠端 BreezyVoice 通訊失敗：{type(exc).__name__}'
        finally:
            if launched:
                try:
                    client.delete(path).raise_for_status()
                except httpx.HTTPError as exc:
                    raise ExecutionUncertain('無法確認遠端 BreezyVoice 已停止；保留 GCC 工作名額。') from exc
    if cancelled:
        report(status='cancelled', runtime_state={'phase': 'cancelled'}, message='已確認遠端 BreezyVoice 停止。')
    elif audio is None:
        raise RuntimeError(failure or 'BreezyVoice 未回傳音訊。')
    else:
        artifact = upload_artifact(audio, 'speech.wav', 'audio/wav')
        report(status='completed', progress=100, runtime_state={'phase': 'completed'},
               message='語音已合成，BreezyVoice 程序已退出。',
               result={'runtime': 'dkol', 'simulated': False, 'audio': artifact})
