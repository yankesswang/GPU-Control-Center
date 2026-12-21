"""MCP client API token generation, hashing, RBAC metadata, and catalog definitions."""
import hashlib
import re
import secrets
from collections.abc import Sequence
from typing import Literal

TOKEN_PREFIX = 'gcc_mcp_'
API_TOKEN_PREFIX = 'gcc_api_'
McpRole = Literal['read', 'infer', 'admin']
AllowedApi = Literal['mcp', 'api']
DEFAULT_ALLOWED_APIS: list[str] = ['mcp', 'api']
_VALID_ALLOWED_APIS: tuple[str, ...] = ('mcp', 'api')
ROLE_LEVEL: dict[str, int] = {'read': 1, 'infer': 2, 'admin': 3}

TOOL_CATALOG: list[dict[str, str]] = [
    {
        'name': 'list_resources',
        'role': 'read',
        'category': 'discovery',
        'summary_zh': '列出完整主機、模型目錄與平台概況（向下相容完整快照）。',
        'summary_en': 'List full registered nodes, model catalog, and cluster overview snapshot.',
    },
    {
        'name': 'list_nodes',
        'role': 'read',
        'category': 'discovery',
        'summary_zh': '精簡查詢各運算主機的 GPU 顯存、溫度、功耗、常駐模型與在線狀態。',
        'summary_en': 'List compute hosts with GPU VRAM, utilization, temperature, power, and loaded models.',
    },
    {
        'name': 'list_models',
        'role': 'read',
        'category': 'discovery',
        'summary_zh': '依執行器（Ollama / LM Studio / ComfyUI / vLLM / llama.cpp / MLX）與可用狀態篩選模型清單。',
        'summary_en': 'Filter installed and available models by runtime (Ollama, LM Studio, ComfyUI, vLLM, llama.cpp, MLX) and type.',
    },
    {
        'name': 'run_inference',
        'role': 'infer',
        'category': 'inference',
        'summary_zh': '一站式同步文字推論：提交任務、自動等待完成並直接回傳生成文字與速度。',
        'summary_en': 'Submit a prompt through the central queue, wait for completion, and return generated text.',
    },
    {
        'name': 'chat',
        'role': 'infer',
        'category': 'inference',
        'summary_zh': '多輪對話推論：傳入完整 messages 對話歷史，等待並回傳助理回覆（可帶 session_id 提升 KV 快取命中）。',
        'summary_en': 'Multi-turn chat: send the full message history, wait, and return the assistant reply (session_id aids KV-cache routing).',
    },
    {
        'name': 'generate_image',
        'role': 'infer',
        'category': 'inference',
        'summary_zh': '透過中央排程呼叫 ComfyUI 生成圖片，等待完成並回傳成品 artifact_id。',
        'summary_en': 'Generate images with ComfyUI through the central scheduler and return artifact ids.',
    },
    {
        'name': 'get_artifact',
        'role': 'read',
        'category': 'jobs',
        'summary_zh': '讀取任務產出的成品（圖片會以 MCP 影像內容直接回傳給 Agent）。',
        'summary_en': 'Fetch a generated artifact; images are returned inline as MCP image content.',
    },
    {
        'name': 'submit_job',
        'role': 'infer',
        'category': 'inference',
        'summary_zh': '非同步提交推論任務並立即回傳 job_id，適合批次排隊或長任務。',
        'summary_en': 'Queue an inference job asynchronously and return job_id immediately.',
    },
    {
        'name': 'wait_for_job',
        'role': 'read',
        'category': 'jobs',
        'summary_zh': '在伺服端等待指定任務進入終止狀態並回報進度，減少 Agent 輪詢回合。',
        'summary_en': 'Wait server-side until a job reaches a terminal state or times out, streaming progress.',
    },
    {
        'name': 'list_jobs',
        'role': 'read',
        'category': 'jobs',
        'summary_zh': '查詢近期任務清單，可依狀態（queued/running/completed 等）與來源篩選。',
        'summary_en': 'List recent jobs with optional filtering by status, source tag, and limit.',
    },
    {
        'name': 'get_job',
        'role': 'read',
        'category': 'jobs',
        'summary_zh': '讀取單一任務的狀態、即時生成文字、事件紀錄與最終結果。',
        'summary_en': 'Read a single job status, partial output, event timeline, and saved result.',
    },
    {
        'name': 'explain_wait',
        'role': 'read',
        'category': 'jobs',
        'summary_zh': '查詢任務在佇列中的即時排序、相容主機、工作槽持有者與阻擋原因。',
        'summary_en': 'Inspect live queue rank, compatible hosts, active slot holders, and blockers.',
    },
    {
        'name': 'cancel_job',
        'role': 'infer',
        'category': 'jobs',
        'summary_zh': '取消排隊中任務，或向執行中任務發送安全取消請求（等待生成邊界確認）。',
        'summary_en': 'Cancel a queued job or request confirmed cancellation of a running job.',
    },
    {
        'name': 'retry_job',
        'role': 'infer',
        'category': 'jobs',
        'summary_zh': '以相同提示詞與參數重新建立已失敗或已取消的任務。',
        'summary_en': 'Retry a confirmed failed or cancelled job with its original prompt and parameters.',
    },
    {
        'name': 'get_energy_analytics',
        'role': 'read',
        'category': 'analytics',
        'summary_zh': '查詢即時 GPU 功耗、區間用電度數、時間電價估算、CO2 與逐卡能耗分析。',
        'summary_en': 'Query live GPU power draw, kWh usage, Time-of-Use cost estimates, CO2, and per-GPU breakdown.',
    },
    {
        'name': 'get_hardware_events',
        'role': 'read',
        'category': 'analytics',
        'summary_zh': '查詢硬體告警事件（GPU 過熱、顯存壓力、主機離線等），可依嚴重度、主機與未確認狀態篩選。',
        'summary_en': 'List hardware alerts (GPU over-temperature, VRAM pressure, host offline) filtered by severity, host, or ack state.',
    },
    {
        'name': 'get_hardware_analytics',
        'role': 'read',
        'category': 'analytics',
        'summary_zh': '查詢 GPU 溫度／使用率／顯存歷史摘要、叢集健康分數、逐卡與逐主機剖析與建議。',
        'summary_en': 'Summarize GPU temperature/utilization/VRAM history, fleet health score, per-GPU/host profiles, and insights.',
    },
    {
        'name': 'acknowledge_hardware_events',
        'role': 'admin',
        'category': 'admin',
        'summary_zh': '確認指定硬體告警，或一次確認全部（可限定主機）未處理告警。',
        'summary_en': 'Acknowledge specific hardware alerts, or all open alerts (optionally for one host).',
    },
    {
        'name': 'get_scheduler_state',
        'role': 'read',
        'category': 'scheduler',
        'summary_zh': '查詢動態排程策略、各主機健康與熱模型、多服務公平壓力、即時派送計畫與決策日誌。',
        'summary_en': 'Inspect dynamic scheduler policy, node health/warm models, per-service fair-share pressure, and dispatch plan.',
    },
    {
        'name': 'simulate_dispatch',
        'role': 'read',
        'category': 'scheduler',
        'summary_zh': '以目前即時叢集狀態試算某筆推論請求會被派送至哪台主機、評分拆解與決策動作（不實際入列）。',
        'summary_en': 'Dry-run the dynamic scheduler against live cluster state to preview routing decision and score breakdown.',
    },
    {
        'name': 'manage_model',
        'role': 'admin',
        'category': 'admin',
        'summary_zh': '在指定主機載入或卸載模型（支援 LM Studio / ComfyUI 指定 GPU 與主機密碼解鎖）。',
        'summary_en': 'Load or unload a model on a host (supports GPU placement for LM Studio / ComfyUI).',
    },
    {
        'name': 'set_default_runtime',
        'role': 'admin',
        'category': 'admin',
        'summary_zh': '切換指定主機的預設推論執行器（lmstudio、ollama、vllm、llamacpp 或 mlx）。',
        'summary_en': 'Switch a compute host default inference runtime (lmstudio, ollama, vllm, llamacpp, or mlx).',
    },
    {
        'name': 'set_node_maintenance',
        'role': 'admin',
        'category': 'admin',
        'summary_zh': '開啟或關閉指定主機的維護模式（維護中將暫停接單）。',
        'summary_en': 'Enable or disable maintenance mode on a compute host.',
    },
]

RESOURCE_CATALOG: list[dict[str, str]] = [
    {
        'uri': 'gpu://overview',
        'summary_zh': '叢集總覽快照（在線主機數、任務統計、可用模型數）',
        'summary_en': 'Live cluster overview snapshot (online hosts, job counts, available models)',
    },
    {
        'uri': 'gpu://nodes',
        'summary_zh': '所有運算主機的精簡硬體與常駐模型快照',
        'summary_en': 'Compact hardware telemetry and resident model snapshot across all hosts',
    },
    {
        'uri': 'gpu://models',
        'summary_zh': '所有可用推論模型目錄',
        'summary_en': 'Catalog of available inference models',
    },
]

PROMPT_CATALOG: list[dict[str, str]] = [
    {
        'name': 'cluster_health_check',
        'summary_zh': '檢查叢集 GPU 負載、排隊瓶頸、離線主機與能耗狀況並產出維運報告',
        'summary_en': 'Inspect GPU load, queue bottlenecks, offline hosts, and power draw for an ops report',
    },
    {
        'name': 'run_local_llm',
        'summary_zh': '自動挑選最佳可用本機模型並透過中央排程執行提示詞',
        'summary_en': 'Pick the best available local model and execute a prompt through the central scheduler',
    },
]

API_ENDPOINT_CATALOG: list[dict[str, str]] = [
    {
        'method': 'GET',
        'path': '/v1/models',
        'role': 'read',
        'category': 'openai',
        'summary_zh': 'OpenAI 相容端點：列出目前可用的文字與影像模型清單。',
        'summary_en': 'OpenAI-compatible endpoint listing available text and image models.',
    },
    {
        'method': 'POST',
        'path': '/v1/chat/completions',
        'role': 'infer',
        'category': 'openai',
        'summary_zh': 'OpenAI 相容對話補全端點，經由中央排程佇列執行文字生成（支援串流與 Tool Calling）。',
        'summary_en': 'OpenAI-compatible chat completions routed through the central scheduler (supports streaming & tool calling).',
    },
    {
        'method': 'POST',
        'path': '/v1/embeddings',
        'role': 'infer',
        'category': 'openai',
        'summary_zh': 'OpenAI 相容向量嵌入端點，經由中央排程佇列在 Ollama / LM Studio / vLLM / llama.cpp 計算文本向量。',
        'summary_en': 'OpenAI-compatible embeddings routed through the central scheduler across Ollama, LM Studio, vLLM, and llama.cpp.',
    },
    {
        'method': 'POST',
        'path': '/v1/messages',
        'role': 'infer',
        'category': 'openai',
        'summary_zh': 'Anthropic Messages 相容端點，支援 Claude Code（ANTHROPIC_BASE_URL）與 Anthropic SDK 直連本機排程佇列。',
        'summary_en': 'Anthropic Messages compatible endpoint enabling Claude Code (ANTHROPIC_BASE_URL) and Anthropic SDK clients.',
    },
    {
        'method': 'POST',
        'path': '/v1/images/generations',
        'role': 'infer',
        'category': 'openai',
        'summary_zh': 'OpenAI 相容影像生成端點，透過 ComfyUI / 本機影像工作節點生成圖片。',
        'summary_en': 'OpenAI-compatible image generation endpoint backed by ComfyUI / local image workers.',
    },
    {
        'method': 'POST',
        'path': '/api/v1/text/generate',
        'role': 'infer',
        'category': 'text',
        'summary_zh': '原生文字生成端點，支援同步等待、非同步入列、冪等鍵與 Webhook 通知。',
        'summary_en': 'Native text generation endpoint supporting sync/async execution, idempotency keys, and webhooks.',
    },
    {
        'method': 'POST',
        'path': '/api/v1/images/generate',
        'role': 'infer',
        'category': 'image',
        'summary_zh': '原生影像生成端點，支援工作流參數、尺寸設定、成品保存與 Webhook 回呼。',
        'summary_en': 'Native image generation endpoint with workflow parameters, dimensions, artifact storage, and webhooks.',
    },
    {
        'method': 'POST',
        'path': '/api/v1/jobs',
        'role': 'infer',
        'category': 'jobs',
        'summary_zh': '通用任務提交端點，可提交文字或影像推論任務至中央排程佇列。',
        'summary_en': 'Submit a generic text or image inference job to the central scheduler queue.',
    },
    {
        'method': 'GET',
        'path': '/api/v1/jobs',
        'role': 'read',
        'category': 'jobs',
        'summary_zh': '查詢任務列表，可依狀態、來源標籤與筆數上限篩選。',
        'summary_en': 'List jobs with optional filtering by status, source tag, and limit.',
    },
    {
        'method': 'GET',
        'path': '/api/v1/jobs/{job_id}',
        'role': 'read',
        'category': 'jobs',
        'summary_zh': '查詢單一任務的狀態、進度、生成結果、成品清單與事件日誌。',
        'summary_en': 'Inspect a single job status, progress, result payload, artifacts, and event timeline.',
    },
    {
        'method': 'GET',
        'path': '/api/v1/jobs/{job_id}/stream',
        'role': 'read',
        'category': 'jobs',
        'summary_zh': '以 Server-Sent Events (SSE) 即時串流任務進度、生成文字與終止事件。',
        'summary_en': 'Stream real-time job progress, partial output, and terminal events over Server-Sent Events (SSE).',
    },
    {
        'method': 'POST',
        'path': '/api/v1/jobs/{job_id}/cancel',
        'role': 'infer',
        'category': 'jobs',
        'summary_zh': '取消排隊中任務，或向執行中任務發送安全取消請求。',
        'summary_en': 'Cancel a queued job or request graceful cancellation of a running job.',
    },
    {
        'method': 'POST',
        'path': '/api/v1/jobs/{job_id}/retry',
        'role': 'infer',
        'category': 'jobs',
        'summary_zh': '重新提交已失敗或已取消的任務並保留原始提示詞與參數。',
        'summary_en': 'Retry a failed or cancelled job with its original prompt and parameters.',
    },
    {
        'method': 'POST',
        'path': '/api/v1/jobs/{job_id}/resolve',
        'role': 'admin',
        'category': 'jobs',
        'summary_zh': '強制結案狀態未確認（unknown）的任務為 failed 或 cancelled 並釋放主機工作槽（需要 admin 權限）。',
        'summary_en': 'Resolve an unconfirmed (unknown) job to failed or cancelled and release its host slot (requires admin role).',
    },
    {
        'method': 'GET',
        'path': '/api/v1/artifacts/{artifact_id}',
        'role': 'read',
        'category': 'artifacts',
        'summary_zh': '下載或讀取由影像生成任務產出的靜態成品檔案。',
        'summary_en': 'Download or retrieve a generated image artifact file by artifact ID.',
    },
    {
        'method': 'GET',
        'path': '/api/v1/models',
        'role': 'read',
        'category': 'discovery',
        'summary_zh': '查詢叢集內已安裝與可用的模型目錄與執行器資訊。',
        'summary_en': 'List installed and available models with runtime and host metadata.',
    },
    {
        'method': 'GET',
        'path': '/api/v1/nodes',
        'role': 'read',
        'category': 'discovery',
        'summary_zh': '查詢各運算主機狀態、GPU 顯存、負載與常駐模型。',
        'summary_en': 'List compute hosts with status, GPU VRAM, load telemetry, and resident models.',
    },
    {
        'method': 'GET',
        'path': '/api/v1/scheduler/state',
        'role': 'read',
        'category': 'scheduler',
        'summary_zh': '查詢動態排程器策略、佇列派送計畫、主機健康與公平性指標。',
        'summary_en': 'Inspect dynamic scheduler policy, dispatch plan, node health, and fairness metrics.',
    },
    {
        'method': 'POST',
        'path': '/api/v1/nodes/{node_id}/model-actions',
        'role': 'admin',
        'category': 'admin',
        'summary_zh': '在指定運算主機執行模型載入或卸載操作（需要 admin 權限）。',
        'summary_en': 'Load or unload a model on a specific compute host (requires admin role).',
    },
]


def normalize_allowed_apis(raw: Sequence[str] | None) -> list[str]:
    if raw is None or len(raw) == 0:
        return list(DEFAULT_ALLOWED_APIS)
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, str):
            raise ValueError(f'Invalid allowed_api value: {item!r}')
        val = item.strip().lower()
        if val not in _VALID_ALLOWED_APIS:
            raise ValueError(f'Unsupported allowed_api: {item!r}. Expected one of: mcp, api')
        seen.add(val)
    return [api for api in _VALID_ALLOWED_APIS if api in seen]


def role_allows(granted_role: str, required_role: str) -> bool:
    return ROLE_LEVEL.get(granted_role, 0) >= ROLE_LEVEL.get(required_role, 99)


def hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode('utf-8')).hexdigest()


def generate_token(allowed_apis: Sequence[str] | None = None) -> tuple[str, str, str]:
    """Return (raw_token, display_prefix, sha256_hex)."""
    normalized = normalize_allowed_apis(allowed_apis) if allowed_apis is not None else None
    prefix_tag = API_TOKEN_PREFIX if normalized == ['api'] else TOKEN_PREFIX
    raw = prefix_tag + secrets.token_urlsafe(32)
    prefix = raw[:16]
    return raw, prefix, hash_token(raw)


def sanitize_source_tag(
    name: str,
    source_tag: str | None = None,
    allowed_apis: Sequence[str] | None = None,
) -> str:
    candidate = (source_tag or '').strip()
    if not candidate:
        normalized = normalize_allowed_apis(allowed_apis) if allowed_apis is not None else None
        slug = re.sub(r'[^a-zA-Z0-9._-]+', '-', name.strip().lower()).strip('-')
        if normalized == ['api']:
            candidate = f'api:{slug[:60]}' if slug else 'api-client'
        else:
            candidate = f'mcp:{slug[:60]}' if slug else 'mcp-agent'
    return candidate[:80]


def serialize_token(tok) -> dict:
    return {
        'id': tok.id,
        'name': tok.name,
        'source_tag': tok.source_tag,
        'role': tok.role,
        'allowed_apis': list(getattr(tok, 'allowed_apis', None) or DEFAULT_ALLOWED_APIS),
        'token_prefix': tok.token_prefix,
        'notes': tok.notes,
        'request_count': tok.request_count,
        'last_used_at': tok.last_used_at,
        'created_at': tok.created_at,
        'revoked_at': tok.revoked_at,
        'active': tok.revoked_at is None,
    }
