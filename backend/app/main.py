import asyncio
import base64
import binascii
import hmac
import os
from contextlib import asynccontextmanager, suppress
from datetime import date, timedelta
from typing import Literal
from uuid import uuid4

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from pydantic import BaseModel, Field, model_validator
from sqlalchemy import and_, or_, func, inspect, select, text, update
from sqlalchemy.dialects.postgresql import insert
from .db import Session, engine
from .models import (
    DEFAULT_TIERED_RATES,
    DEFAULT_TOU_SCHEDULE,
    ElectricityBill,
    Event,
    HardwareEvent,
    Job,
    JobArtifact,
    McpToken,
    Node,
    SchedulerDecision,
    SchedulerPolicy,
    now,
)
from .artifacts import delete_artifact_file, load_artifact_bytes, store_artifact_file
from .webhooks import schedule_webhook_delivery
from .energy import (
    TARIFF_PRESETS,
    compute_energy_analytics,
    export_energy_csv,
    get_or_create_tariff,
    list_tariff_presets,
    record_power_sample,
)
from .hardware_history import compute_hardware_analytics, export_hardware_csv, record_hardware_sample
from .scheduler import (
    POLICY_PRESETS,
    build_scheduler_state,
    check_admission,
    compute_cache_routing_keys,
    explain_job_scheduling,
    get_or_create_policy,
    normalize_model_key,
    pick_best_candidate_model,
    select_job_for_claim,
    serialize_policy,
    simulate_dispatch,
)
from .connections import AddConnectionInput, ConnectionInput, discover_services
from .mcp_auth import (
    API_ENDPOINT_CATALOG,
    PROMPT_CATALOG,
    RESOURCE_CATALOG,
    TOOL_CATALOG,
    AllowedApi,
    McpRole,
    generate_token,
    hash_token,
    normalize_allowed_apis,
    sanitize_source_tag,
    serialize_token,
)
from .host_auth import (
    check_rate_limit,
    clear_auth_failures,
    clear_browser_unlocks,
    get_node_unlock_expiry,
    hash_password,
    issue_unlock,
    record_auth_failure,
    revoke_unlock,
    validate_new_password,
    verify_password,
)
from .metrics import PROMETHEUS_CONTENT_TYPE, render_prometheus_metrics, verify_metrics_access
from .remote_connections import supervise_remote_connections
from .ssh_telemetry import SSHLogin, SSHOverviewLogin, TelemetryError, public_key_info, ssh_telemetry
from . import web_auth
from sqlalchemy.exc import IntegrityError

ACTIVE = ('running', 'cancelling', 'unknown')
MODELS = [{'id': 'demo.progress', 'name': '排程驗證工作', 'runtime': 'demo',
           'description': '模擬步驟與進度，不執行 AI 推論。', 'capability': 'demo.progress'}]


def record(db, job, message):
    db.add(Event(job_id=job.id, message=message))


def encode(obj):
    return {c.key: getattr(obj, c.key) for c in inspect(obj).mapper.column_attrs}


def public_job_dict(job) -> dict:
    data = encode(job)
    params = data.get('parameters')
    if isinstance(params, dict) and 'webhook_secret' in params:
        clean_params = dict(params)
        clean_params.pop('webhook_secret', None)
        data['parameters'] = clean_params
    return data


def node_dict(node, request: Request | None = None):
    data = encode(node)
    if node.connection_host:
        comfy_url = (node.connection_services or {}).get('comfyui')
        data['metrics'] = ssh_telemetry.overlay(
            node.id, node.metrics, include_placement=True, comfyui_url=comfy_url,
        )
        data['ssh_telemetry'] = ssh_telemetry.status(
            node.id,
            auto_connect=bool(node.ssh_auto_connect),
            username=node.ssh_username,
            port=node.ssh_port or 22,
        )
    data.pop('ssh_username', None)
    data.pop('ssh_port', None)
    data.pop('ssh_auto_connect', None)
    data.pop('auth_password_hash', None)
    data.pop('auth_version', None)
    expires_at = get_node_unlock_expiry(request, node)
    data['auth_required'] = bool(node.auth_password_hash)
    data['auth_unlocked'] = expires_at is not None
    data['auth_unlock_expires_at'] = expires_at
    data['status'] = 'offline' if node.last_seen < now() - timedelta(seconds=20) else ('maintenance' if node.maintenance else 'online')
    if node.connection_host and not any(node.metrics.get(p, {}).get('status') == 'online' for p in ('lmstudio', 'ollama', 'comfyui', 'vllm', 'llamacpp')):
        data['status'] = 'offline'
    return data


def queue_order():
    effective = Job.priority + func.extract('epoch', now() - Job.created_at) / 30
    return effective.desc(), Job.created_at, Job.id


def reconcile():
    with Session.begin() as db:
        jobs = db.scalars(select(Job).where(Job.status.in_(('running', 'cancelling')), Job.lease_until < now()).with_for_update(skip_locked=True)).all()
        for job in jobs:
            job.status = 'unknown'
            job.error = '執行租約逾時，等待 Agent 確認；不會自動重新派送。'
            record(db, job, job.error)


async def sweep():
    while True:
        await asyncio.sleep(5)
        try:
            await asyncio.to_thread(reconcile)
        except Exception:
            import logging
            logging.getLogger(__name__).exception('Lease reconciliation failed')


def fetch_ssh_autoconnect_targets() -> list[tuple[str, str, str, int]]:
    with Session() as db:
        nodes = db.scalars(
            select(Node).where(
                Node.connection_host.is_not(None),
                Node.ssh_auto_connect.is_(True),
                Node.ssh_username.is_not(None),
            )
        ).all()
        return [
            (node.id, node.connection_host, node.ssh_username, node.ssh_port or 22)
            for node in nodes
            if node.connection_host and node.ssh_username
        ]


def persist_ssh_autoconnect_metrics(node_ids: list[str]) -> None:
    with Session.begin() as db:
        for node_id in node_ids:
            node = db.get(Node, node_id, with_for_update=True)
            if node and node.connection_host:
                node.metrics = ssh_telemetry.overlay(node_id, node.metrics)


@asynccontextmanager
async def lifespan(app):
    task = asyncio.create_task(sweep())
    remote_task = asyncio.create_task(supervise_remote_connections())
    ssh_task = asyncio.create_task(
        ssh_telemetry.run(fetch_ssh_autoconnect_targets, persist_ssh_autoconnect_metrics)
    )
    yield
    ssh_task.cancel()
    with suppress(asyncio.CancelledError):
        await ssh_task
    remote_task.cancel()
    with suppress(asyncio.CancelledError):
        await remote_task
    task.cancel()
    with suppress(asyncio.CancelledError):
        await task
    engine.dispose()


app = FastAPI(title='GPU Control Center', version='0.1.0', lifespan=lifespan)
app.add_middleware(web_auth.WebAuthMiddleware)


def agent_auth(x_agent_token: str = Header(default='')):
    expected = os.getenv('AGENT_TOKEN', '')
    if not expected or not hmac.compare_digest(expected, x_agent_token):
        raise HTTPException(401, 'Invalid agent token')


def internal_auth(x_internal_token: str = Header(default='')):
    """Server-to-server auth for the MCP container; GPU hosts never receive this token."""
    expected = os.getenv('INTERNAL_API_TOKEN', '').strip()
    if not expected or not hmac.compare_digest(expected.encode('utf-8'), x_internal_token.encode('utf-8')):
        raise HTTPException(401, 'Invalid internal token')


class LmStudioLoadConfig(BaseModel):
    context_length: int | None = Field(default=None, ge=256, le=262144)
    gpu_offload_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    eval_batch_size: int | None = Field(default=None, ge=16, le=8192)
    flash_attention: bool | None = None
    offload_kv_cache_to_gpu: bool | None = None
    kv_cache_quantization: Literal['f16', 'q8_0', 'q4_0'] | None = None
    keep_model_in_memory: bool | None = None
    try_mmap: bool | None = None
    seed: int | None = Field(default=None, ge=0, le=2147483647)


class JobInput(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    source: str = Field(default='console', min_length=1, max_length=80)
    model: str = Field(default='demo.progress', min_length=1, max_length=100)
    priority: int = Field(default=0, ge=0, le=10)
    steps: int = Field(default=20, ge=1, le=150)
    prompt: str = Field(default='', max_length=32000)
    system_prompt: str | None = Field(default=None, max_length=16000)
    max_tokens: int = Field(default=256, ge=1, le=32768)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=0, le=500)
    min_p: float | None = Field(default=None, ge=0.0, le=1.0)
    repeat_penalty: float | None = Field(default=None, ge=0.5, le=2.5)
    presence_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    frequency_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    seed: int | None = Field(default=None, ge=0, le=2147483647)
    stop: str | list[str] | None = None
    num_ctx: int | None = Field(default=None, ge=256, le=262144)
    reasoning_effort: Literal['off', 'on', 'low', 'medium', 'high'] | None = None
    think: bool | None = None
    # ComfyUI image / workflow parameters
    task_type: Literal['text_generate', 'image_generate', 'comfy_workflow'] | None = None
    negative_prompt: str | None = Field(default=None, max_length=16000)
    width: int | None = Field(default=None, ge=256, le=2048)
    height: int | None = Field(default=None, ge=256, le=2048)
    cfg: float | None = Field(default=None, ge=0.0, le=30.0)
    sampler_name: str | None = Field(default=None, max_length=64)
    scheduler: str | None = Field(default=None, max_length=64)
    denoise: float | None = Field(default=None, ge=0.05, le=1.0)
    batch_size: int | None = Field(default=None, ge=1, le=8)
    weight_dtype: Literal['default', 'fp8_e4m3fn', 'fp8_e4m3fn_fast', 'fp8_e5m2'] | None = None
    clip_name: str | None = Field(default=None, max_length=200)
    clip_type: str | None = Field(default=None, max_length=40)
    vae_name: str | None = Field(default=None, max_length=200)
    lora_name: str | None = Field(default=None, max_length=200)
    lora_strength_model: float | None = Field(default=None, ge=-2.0, le=3.0)
    lora_strength_clip: float | None = Field(default=None, ge=-2.0, le=3.0)
    gpu_index: int | None = Field(default=None, ge=0, le=32)
    input_image: str | None = None
    workflow: dict | None = None
    overrides: dict | None = None
    sla_class: Literal['realtime', 'interactive', 'standard', 'batch', 'background'] | None = None
    deadline_seconds: int | None = Field(default=None, ge=5, le=86400)
    preferred_node_id: str | None = Field(default=None, max_length=100)
    fallback_models: list[str] | None = Field(default=None, max_length=5)
    allow_defer: bool | None = None
    session_id: str | None = Field(default=None, max_length=128)

    @model_validator(mode='after')
    def normalize_stop(self):
        if self.stop is not None:
            raw = [self.stop] if isinstance(self.stop, str) else list(self.stop)
            cleaned = [s for s in raw if isinstance(s, str) and s != '']
            if len(cleaned) > 16:
                raise ValueError('stop supports at most 16 sequences')
            if any(len(s) > 128 for s in cleaned):
                raise ValueError('each stop sequence must be at most 128 characters')
            self.stop = cleaned or None
        if self.system_prompt is not None:
            self.system_prompt = self.system_prompt.strip() or None
        return self


class SchedulerPolicyUpdate(BaseModel):
    mode: Literal['balanced', 'compute_first', 'idle_first', 'latency_first', 'fair_share', 'throughput_warm', 'thermal_eco'] = 'balanced'
    apply_preset: bool = False
    weight_priority: float = Field(default=1.0, ge=0.0, le=10.0)
    weight_aging: float = Field(default=1.0, ge=0.0, le=10.0)
    weight_deadline: float = Field(default=2.5, ge=0.0, le=10.0)
    weight_fairness: float = Field(default=2.2, ge=0.0, le=10.0)
    weight_warm_affinity: float = Field(default=2.8, ge=0.0, le=10.0)
    weight_cache_affinity: float = Field(default=1.6, ge=0.0, le=10.0)
    weight_compute: float = Field(default=1.8, ge=0.0, le=10.0)
    weight_idle: float = Field(default=2.2, ge=0.0, le=10.0)
    weight_node_health: float = Field(default=1.8, ge=0.0, le=10.0)
    weight_sjf: float = Field(default=0.8, ge=0.0, le=10.0)
    aging_interval_s: float = Field(default=30.0, ge=5.0, le=600.0)
    fairness_window_s: int = Field(default=300, ge=30, le=3600)
    max_queued_per_source: int = Field(default=0, ge=0, le=500)
    source_weights: dict[str, float] = Field(default_factory=dict)
    thermal_soft_c: float = Field(default=80.0, ge=50.0, le=95.0)
    thermal_hard_c: float = Field(default=88.0, ge=55.0, le=100.0)
    vram_guard_pct: float = Field(default=94.0, ge=50.0, le=100.0)
    ram_guard_pct: float = Field(default=92.0, ge=50.0, le=100.0, allow_inf_nan=False)
    ram_min_available_gb: float = Field(default=4.0, ge=0.0, le=1024.0, allow_inf_nan=False)
    memory_psi_guard_pct: float = Field(default=20.0, ge=0.0, le=100.0, allow_inf_nan=False)
    protect_display_gpu: bool = True
    auto_resource_recovery: bool = True
    recovery_idle_s: int = Field(default=30, ge=10, le=3600)
    recovery_cooldown_s: int = Field(default=60, ge=10, le=3600)
    comfyui_busy_penalty: float = Field(default=2.0, ge=0.0, le=10.0)
    defer_batch_on_peak_tariff: bool = False
    route_reservation_s: int = Field(default=8, ge=0, le=60)
    routing_margin: float = Field(default=1.0, ge=0.1, le=20.0)
    circuit_breaker_threshold: int = Field(default=3, ge=0, le=20)
    circuit_breaker_cooldown_s: int = Field(default=60, ge=5, le=3600)

    @model_validator(mode='after')
    def validate_policy(self):
        if self.thermal_hard_c <= self.thermal_soft_c:
            raise ValueError('thermal_hard_c must be greater than thermal_soft_c')
        cleaned: dict[str, float] = {}
        for k, v in (self.source_weights or {}).items():
            key = str(k).strip()[:80]
            if not key:
                continue
            val = float(v)
            if val < 0.1 or val > 10.0:
                raise ValueError('source_weights values must be between 0.1 and 10.0')
            cleaned[key] = round(val, 2)
        if len(cleaned) > 100:
            raise ValueError('source_weights supports at most 100 services')
        self.source_weights = cleaned
        return self


class SchedulerSimulateInput(BaseModel):
    model: str = Field(min_length=1, max_length=100)
    source: str = Field(default='simulator', min_length=1, max_length=80)
    priority: int = Field(default=0, ge=0, le=10)
    max_tokens: int = Field(default=256, ge=1, le=2048)
    sla_class: Literal['realtime', 'interactive', 'standard', 'batch', 'background'] = 'standard'
    deadline_seconds: int | None = Field(default=None, ge=5, le=86400)
    preferred_node_id: str | None = Field(default=None, max_length=100)
    fallback_models: list[str] | None = Field(default=None, max_length=5)
    allow_defer: bool | None = None
    session_id: str | None = Field(default=None, max_length=128)
    prompt_prefix: str | None = Field(default=None, max_length=4000)


class ModelSpec(BaseModel):
    id: str = Field(min_length=1, max_length=100)
    name: str = Field(min_length=1, max_length=100)
    runtime: Literal['ollama', 'lmstudio', 'comfyui', 'vllm', 'llamacpp']
    model_type: str = Field(default='llm', max_length=30)
    runtime_model: str = Field(min_length=1, max_length=90)
    capability: str = Field(min_length=1, max_length=100)
    description: str = Field(default='', max_length=500)
    size_bytes: int | None = Field(default=None, ge=0)
    max_context_length: int | None = Field(default=None, ge=1)


class Heartbeat(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    mode: Literal['demo', 'host']
    capabilities: list[str] = Field(default_factory=list, max_length=200)
    model_catalog: list[ModelSpec] = Field(default_factory=list, max_length=200)
    metrics: dict = Field(default_factory=dict)


class NodeNameUpdate(BaseModel):
    name: str = Field(min_length=1, max_length=100)

    @model_validator(mode='after')
    def clean_name(self):
        self.name = self.name.strip()
        if not self.name:
            raise ValueError('name cannot be blank')
        return self


class Maintenance(BaseModel):
    enabled: bool


class RuntimePreference(BaseModel):
    runtime: Literal['lmstudio', 'ollama', 'vllm', 'llamacpp']


class ModelAliasUpdate(BaseModel):
    model: str = Field(min_length=1, max_length=100)
    alias: str = Field(default='', max_length=100)


class ModelNoteUpdate(BaseModel):
    model: str = Field(min_length=1, max_length=100)
    # None = keep auto-derived value; '' / [] = explicitly blank.
    summary: str | None = Field(default=None, max_length=120)
    tags: list[str] | None = Field(default=None, max_length=12)
    reset: bool = False


class HiddenModelsUpdate(BaseModel):
    hide: list[str] = Field(default_factory=list, max_length=200)
    unhide: list[str] = Field(default_factory=list, max_length=200)


class ModelAction(BaseModel):
    model: str = Field(min_length=1, max_length=100)
    action: Literal['load', 'unload']
    gpu_indices: list[int] | None = Field(default=None, max_length=32)
    replace: bool = False
    source: str | None = Field(default=None, max_length=60)
    clip_type: str | None = Field(default=None, max_length=40)
    clip_device: Literal['default', 'cpu'] | None = None
    weight_dtype: Literal['default', 'fp8_e4m3fn', 'fp8_e4m3fn_fast', 'fp8_e5m2'] | None = None
    load_config: LmStudioLoadConfig | None = None


class HostUnlockInput(BaseModel):
    password: str = Field(min_length=1, max_length=128)
    remember_browser: bool = False


class HostPasswordUpdate(BaseModel):
    current_password: str | None = Field(default=None, max_length=128)
    new_password: str | None = Field(default=None, max_length=128)


class Report(BaseModel):
    node_id: str
    attempt_id: str
    progress: float = Field(ge=0, le=100)
    status: Literal['running', 'completed', 'cancelled', 'failed', 'unknown'] = 'running'
    message: str | None = Field(default=None, max_length=2000)
    result: dict | None = None
    runtime_state: dict | None = None


def _normalize_currency_code(code: str) -> str:
    cleaned = (code or '').strip().upper()
    if len(cleaned) != 3 or not cleaned.isalpha():
        raise ValueError('currency must be a 3-letter ISO-4217 code (e.g. USD, TWD, EUR, JPY)')
    return cleaned


class TouWindowInput(BaseModel):
    start: int = Field(ge=0, le=23)
    end: int = Field(ge=1, le=24)
    tier: Literal['peak', 'mid_peak', 'off_peak'] = 'peak'

    @model_validator(mode='after')
    def check_bounds(self):
        if self.start == self.end:
            raise ValueError('TOU window start and end hours must differ')
        return self


class TouScheduleInput(BaseModel):
    weekday: list[TouWindowInput] = Field(default_factory=list, max_length=12)
    saturday: list[TouWindowInput] = Field(default_factory=list, max_length=12)
    sunday: list[TouWindowInput] = Field(default_factory=list, max_length=12)


class TieredRateBracketInput(BaseModel):
    up_to_kwh: float | None = Field(default=None, gt=0, le=1000000)
    rate: float = Field(ge=0, le=1000)
    non_summer_rate: float | None = Field(default=None, ge=0, le=1000)


class TariffUpdate(BaseModel):
    apply_preset: str | None = Field(default=None, max_length=40)
    currency: str = Field(default='TWD', min_length=3, max_length=8)
    tariff_mode: Literal['flat', 'tiered', 'tou_tw', 'tou_custom', 'tou_3tier'] = 'tou_tw'
    use_seasonal_rates: bool = True
    flat_rate: float = Field(default=3.85, ge=0, le=1000)
    peak_rate: float = Field(default=5.06, ge=0, le=1000)
    mid_peak_rate: float = Field(default=4.46, ge=0, le=1000)
    off_peak_rate: float = Field(default=2.06, ge=0, le=1000)
    non_summer_peak_rate: float = Field(default=4.86, ge=0, le=1000)
    non_summer_mid_peak_rate: float = Field(default=4.06, ge=0, le=1000)
    non_summer_off_peak_rate: float = Field(default=1.99, ge=0, le=1000)
    peak_start_hour: int = Field(default=9, ge=0, le=23)
    peak_end_hour: int = Field(default=24, ge=1, le=24)
    weekend_off_peak: bool = True
    tou_schedule: TouScheduleInput = Field(
        default_factory=lambda: TouScheduleInput.model_validate(DEFAULT_TOU_SCHEDULE)
    )
    non_summer_tou_schedule: TouScheduleInput | None = None
    billing_cycle_months: Literal[1, 2] = 1
    tiered_baseline_kwh: float = Field(default=0.0, ge=0.0, le=100000.0)
    tiered_rates: list[TieredRateBracketInput] = Field(
        default_factory=lambda: [TieredRateBracketInput.model_validate(r) for r in DEFAULT_TIERED_RATES],
        min_length=1,
        max_length=12,
    )
    fixed_monthly_charge: float = Field(default=0.0, ge=0.0, le=1000000.0)
    tax_rate_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    summer_months: list[int] = Field(default_factory=lambda: [6, 7, 8, 9], max_length=12)
    timezone_offset_hours: float = Field(default=8.0, ge=-12.0, le=14.0)
    pue_factor: float = Field(default=1.12, ge=1.0, le=3.0)
    base_host_watts: float = Field(default=85.0, ge=0.0, le=5000.0)
    co2_kg_per_kwh: float = Field(default=0.494, ge=0.0, le=5.0)
    monthly_budget: float | None = Field(default=3000.0, ge=0.0, le=10000000.0)

    @model_validator(mode='after')
    def check_tariff(self):
        self.currency = _normalize_currency_code(self.currency)
        if self.apply_preset is not None and self.apply_preset not in TARIFF_PRESETS:
            raise ValueError(f'Unknown tariff preset: {self.apply_preset}')
        cleaned = sorted({int(m) for m in self.summer_months if 1 <= int(m) <= 12})
        if len(cleaned) != len(self.summer_months):
            raise ValueError('summer_months must contain unique integers between 1 and 12')
        self.summer_months = cleaned
        finite_caps = [b.up_to_kwh for b in self.tiered_rates if b.up_to_kwh is not None]
        if len(set(finite_caps)) != len(finite_caps):
            raise ValueError('tiered_rates upper bounds (up_to_kwh) must be unique')
        unbounded_count = sum(1 for b in self.tiered_rates if b.up_to_kwh is None)
        if unbounded_count > 1:
            raise ValueError('tiered_rates can contain at most one unbounded top tier')
        return self


class BillInput(BaseModel):
    billing_date: str = Field(min_length=10, max_length=10)
    period_start: str = Field(min_length=10, max_length=10)
    period_end: str = Field(min_length=10, max_length=10)
    label: str = Field(min_length=1, max_length=120)
    category: Literal['utility_bill', 'smart_plug', 'meter_reading', 'other'] = 'utility_bill'
    node_id: str | None = Field(default=None, max_length=100)
    kwh: float = Field(gt=0, le=10000000)
    cost: float = Field(ge=0, le=100000000)
    currency: str = Field(default='TWD', min_length=3, max_length=8)
    peak_kwh: float | None = Field(default=None, ge=0, le=10000000)
    off_peak_kwh: float | None = Field(default=None, ge=0, le=10000000)
    notes: str | None = Field(default=None, max_length=1000)

    @model_validator(mode='after')
    def validate_dates(self):
        self.currency = _normalize_currency_code(self.currency)
        try:
            date.fromisoformat(self.billing_date)
            d_start = date.fromisoformat(self.period_start)
            d_end = date.fromisoformat(self.period_end)
        except ValueError as exc:
            raise ValueError('Dates must follow YYYY-MM-DD format') from exc
        if d_end < d_start:
            raise ValueError('period_end must be on or after period_start')
        self.label = self.label.strip()
        if not self.label:
            raise ValueError('label cannot be blank')
        if self.node_id is not None:
            self.node_id = self.node_id.strip() or None
        if self.notes is not None:
            self.notes = self.notes.strip() or None
        return self


class HardwareEventInput(BaseModel):
    node_id: str = Field(min_length=1, max_length=100)
    gpu_index: int | None = Field(default=None, ge=0, le=32)
    severity: Literal['info', 'warning', 'critical'] = 'info'
    event_type: str = Field(default='manual_note', min_length=1, max_length=40)
    message: str = Field(min_length=1, max_length=1000)


class HardwareEventAck(BaseModel):
    acknowledged: bool = True


class McpTokenCreate(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    source_tag: str | None = Field(default=None, max_length=80)
    role: McpRole = 'infer'
    allowed_apis: list[AllowedApi] | None = None
    notes: str | None = Field(default=None, max_length=500)

    @model_validator(mode='after')
    def clean_fields(self):
        self.name = self.name.strip()
        if not self.name:
            raise ValueError('name cannot be blank')
        if self.notes is not None:
            self.notes = self.notes.strip() or None
        self.allowed_apis = normalize_allowed_apis(self.allowed_apis)
        self.source_tag = sanitize_source_tag(self.name, self.source_tag, allowed_apis=self.allowed_apis)
        return self


class McpTokenVerify(BaseModel):
    token: str = Field(default='', max_length=256)


class AgentArtifactUpload(BaseModel):
    node_id: str = Field(min_length=1, max_length=100)
    attempt_id: str = Field(min_length=1, max_length=64)
    filename: str = Field(min_length=1, max_length=255)
    mime_type: str = Field(default='image/png', min_length=1, max_length=100)
    data_base64: str = Field(min_length=1)


class WebAuthLoginInput(BaseModel):
    username: str = Field(default='', max_length=128)
    password: str = Field(default='', max_length=256)


@app.get('/health')
def health():
    with Session() as db:
        db.execute(text('SELECT 1'))
    return {'status': 'ok', 'database': 'ok'}


@app.get('/metrics')
def prometheus_metrics(request: Request):
    verify_metrics_access(request)
    with Session() as db:
        body = render_prometheus_metrics(db)
    return Response(content=body, media_type=PROMETHEUS_CONTENT_TYPE)


@app.get('/api/auth/status')
def web_auth_status(request: Request):
    if not web_auth.is_enabled():
        return {'enabled': False, 'authenticated': True, 'username': None}
    username = web_auth.get_authenticated_username(request)
    return {'enabled': True, 'authenticated': username is not None, 'username': username}


@app.post('/api/auth/login')
def web_auth_login(body: WebAuthLoginInput, request: Request, response: Response):
    if not web_auth.is_enabled():
        return {'enabled': False, 'authenticated': True, 'username': None}
    web_auth.check_rate_limit(request)
    if not web_auth.verify_credentials(body.username, body.password):
        web_auth.record_auth_failure(request)
        raise HTTPException(401, 'Invalid username or password.')
    web_auth.clear_auth_failures(request)
    expected_username = web_auth.configured_username()
    web_auth.issue_session(request, response, expected_username)
    return {'enabled': True, 'authenticated': True, 'username': expected_username}


@app.post('/api/auth/logout')
def web_auth_logout(request: Request, response: Response):
    web_auth.clear_session(request, response)
    clear_browser_unlocks(request, response)
    enabled = web_auth.is_enabled()
    return {'enabled': enabled, 'authenticated': not enabled, 'username': None}


@app.get('/api/models')
def models():
    with Session() as db:
        catalog = {}
        if os.getenv('ENABLE_DEMO', 'true').lower() == 'true':
            catalog['demo.progress'] = {**MODELS[0], 'available': True, 'nodes': []}
        for node in db.scalars(select(Node)):
            aliases = node.model_aliases or {}
            hidden = set(node.hidden_models or [])
            for spec in node.model_catalog:
                item = catalog.setdefault(spec['id'], {**spec, 'available': False, 'nodes': [], 'hidden': True})
                if spec['id'] not in hidden:
                    item['hidden'] = False
                if aliases.get(spec['id']) and not item.get('display_name'):
                    item['display_name'] = aliases[spec['id']]
                if not node.maintenance and node.last_seen >= now() - timedelta(seconds=20) and spec['id'] in node.capabilities:
                    item['available'] = True
                    item['nodes'].append(node.id)
        return list(catalog.values())


@app.get('/api/nodes')
def nodes(request: Request):
    with Session() as db:
        return [node_dict(n, request) for n in db.scalars(select(Node).order_by(Node.name))
                if n.mode != 'demo' or os.getenv('ENABLE_DEMO', 'true').lower() == 'true']


@app.post('/api/connections/test')
async def test_connection(body: ConnectionInput):
    return await discover_services(body.url)


@app.post('/api/connections', status_code=201)
async def add_connection(body: AddConnectionInput, request: Request):
    discovered = await discover_services(body.url)
    if not discovered['ok']:
        raise HTTPException(422, discovered['message'])
    services = {s['provider']: s['url'] for s in discovered['services']}
    try:
        with Session.begin() as db:
            # The normalized host, independent of an optional explicit port,
            # represents one scheduler slot even if it exposes several services.
            from urllib.parse import urlsplit
            host = urlsplit(body.url).hostname.lower()
            if db.get(Node, body.name) or db.scalar(select(Node.id).where(Node.connection_host == host)):
                raise HTTPException(409, '此主機名稱或位址已加入。')
            password_hash = hash_password(body.password) if body.password else None
            default_rt = next(
                (p for p in ('lmstudio', 'ollama', 'vllm', 'llamacpp') if p in services),
                'lmstudio',
            )
            node = Node(id=body.name, name=body.name, mode='host', connection_host=host,
                        connection_services=services,
                        auth_password_hash=password_hash,
                        auth_version=1 if password_hash else 0,
                        default_runtime=default_rt,
                        capabilities=[], model_catalog=[], metrics={'remote': True, 'simulated': False, 'gpus': []})
            db.add(node)
            db.flush()
            return node_dict(node, request)
    except IntegrityError:
        raise HTTPException(409, '此主機名稱或位址已加入。')


def verify_host_unlock_password(request: Request, node: Node, password: str) -> None:
    check_rate_limit(request, node.id)
    if not verify_password(password, node.auth_password_hash):
        record_auth_failure(request, node.id)
        raise HTTPException(401, '主機操作密碼錯誤。')
    clear_auth_failures(request, node.id)


def ssh_target(node_id: str, request: Request, operation_password: str | None = None) -> str:
    with Session() as db:
        node = db.get(Node, node_id)
        if not node:
            raise HTTPException(404, 'Node not found')
        if node.mode == 'demo' or not node.connection_host:
            raise HTTPException(422, 'SSH telemetry is available for remote service hosts only.')
        if node.auth_password_hash and get_node_unlock_expiry(request, node) is None:
            if operation_password is not None:
                verify_host_unlock_password(request, node, operation_password)
                return node.connection_host
            raise HTTPException(403, 'Unlock this host before changing SSH monitoring.',
                                headers={'X-Host-Auth-Required': 'true'})
        return node.connection_host


def save_ssh_metrics(
    node_id: str,
    request: Request,
    *,
    ssh_config: tuple[str, int, bool] | None = None,
    disable_auto_connect: bool = False,
):
    with Session.begin() as db:
        node = db.get(Node, node_id, with_for_update=True)
        if not node:
            ssh_telemetry.disconnect(node_id)
            raise HTTPException(404, 'Node not found')
        if ssh_config is not None:
            node.ssh_username, node.ssh_port, node.ssh_auto_connect = ssh_config
        elif disable_auto_connect:
            node.ssh_auto_connect = False
        node.metrics = ssh_telemetry.overlay(node_id, node.metrics)
        return node_dict(node, request)


@app.get('/api/ssh-telemetry/public-key')
def get_ssh_telemetry_public_key():
    try:
        return public_key_info()
    except TelemetryError as exc:
        raise HTTPException(500, detail={'code': exc.code, 'message': exc.message}) from None


@app.post('/api/nodes/{node_id}/ssh-telemetry')
def connect_ssh_telemetry(node_id: str, body: SSHLogin, request: Request):
    host = ssh_target(node_id, request)
    return run_ssh_login(node_id, host, body, request)


@app.post('/api/nodes/{node_id}/ssh-telemetry/connect')
def connect_trusted_ssh_telemetry(node_id: str, body: SSHOverviewLogin, request: Request, response: Response):
    password = body.operation_password.get_secret_value() if body.operation_password else None
    if password is not None and not 1 <= len(password) <= 128:
        raise HTTPException(422, 'Invalid host operation password length.')
    host = ssh_target(node_id, request, password)
    result = run_ssh_login(node_id, host, body, request, trusted_keys=True)
    if password is not None and result['node']['auth_required'] and not result['node']['auth_unlocked']:
        try:
            with Session() as db:
                node = db.get(Node, node_id)
                if not node or not node.auth_password_hash:
                    raise HTTPException(409, 'Host protection changed. Try again.')
                verify_host_unlock_password(request, node, password)
                issue_unlock(request, response, node.id, node.auth_version, remember_browser=True)
                result['node']['auth_unlocked'] = True
        except HTTPException:
            ssh_telemetry.disconnect(node_id)
            with Session.begin() as db:
                node = db.get(Node, node_id, with_for_update=True)
                if node:
                    node.ssh_auto_connect = False
            raise
    return result


def run_ssh_login(node_id: str, host: str, body: SSHLogin, request: Request, *, trusted_keys: bool = False):
    mode = body.resolved_auth_mode()
    if mode in ('password', 'install_key'):
        if body.password is None or not 1 <= len(body.password.get_secret_value()) <= 1024:
            raise HTTPException(422, 'SSH password must contain 1–1024 characters.')
    rate_key = 'ssh:' + node_id
    check_rate_limit(request, rate_key)
    try:
        ssh_telemetry.connect(node_id, host, body, trusted_keys=trusted_keys)
    except TelemetryError as exc:
        if exc.code == 'ssh_host_key_required':
            return {'connected': False, 'code': exc.code, 'fingerprint': exc.fingerprint}
        if exc.code != 'ssh_host_key_unconfigured':
            record_auth_failure(request, rate_key)
        status_code = 401 if exc.code in ('ssh_auth_failed', 'ssh_key_auth_failed') else 422
        raise HTTPException(status_code, detail={'code': exc.code, 'message': exc.message}) from None
    clear_auth_failures(request, rate_key)
    ssh_config = (body.username, body.port, True) if mode in ('key', 'install_key') else None
    return {'connected': True, 'node': save_ssh_metrics(node_id, request, ssh_config=ssh_config)}


@app.delete('/api/nodes/{node_id}/ssh-telemetry')
def disconnect_ssh_telemetry(node_id: str, request: Request):
    ssh_target(node_id, request)
    ssh_telemetry.disconnect(node_id)
    return save_ssh_metrics(node_id, request, disable_auto_connect=True)


@app.post('/api/nodes/{node_id}/auth/unlock')
def unlock_node(node_id: str, body: HostUnlockInput, request: Request, response: Response):
    with Session() as db:
        node = db.get(Node, node_id)
        if not node:
            raise HTTPException(404, 'Node not found')
        if not node.auth_password_hash:
            return {'unlocked': True, 'auth_required': False, 'expires_at': None}
        verify_host_unlock_password(request, node, body.password)
        token, expires_at, ttl = issue_unlock(
            request, response, node.id, node.auth_version, remember_browser=body.remember_browser,
        )
        return {'unlocked': True, 'auth_required': True, 'expires_at': expires_at, 'ttl_seconds': ttl, 'token': token}


@app.post('/api/nodes/{node_id}/auth/lock')
def lock_node(node_id: str, request: Request, response: Response):
    with Session() as db:
        node = db.get(Node, node_id)
        if not node:
            raise HTTPException(404, 'Node not found')
        revoke_unlock(request, response, node.id)
        return {'unlocked': False, 'auth_required': bool(node.auth_password_hash), 'expires_at': None}


@app.patch('/api/nodes/{node_id}/auth/password')
def update_node_password(node_id: str, body: HostPasswordUpdate, request: Request, response: Response):
    new_pw = body.new_password if body.new_password else None
    if new_pw is not None:
        try:
            validate_new_password(new_pw)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
    with Session.begin() as db:
        node = db.get(Node, node_id, with_for_update=True)
        if not node:
            raise HTTPException(404, 'Node not found')
        if node.mode == 'demo':
            raise HTTPException(422, '模擬主機不支援操作密碼設定。')
        if node.auth_password_hash:
            check_rate_limit(request, node_id)
            if not body.current_password or not verify_password(body.current_password, node.auth_password_hash):
                record_auth_failure(request, node_id)
                raise HTTPException(401, '目前密碼錯誤。')
            clear_auth_failures(request, node_id)
        node.auth_password_hash = hash_password(new_pw) if new_pw is not None else None
        node.auth_version = (node.auth_version or 0) + 1
        revoke_unlock(request, response, node.id)
        return node_dict(node, request)


@app.patch('/api/nodes/{node_id}/name')
def rename_node(node_id: str, body: NodeNameUpdate, request: Request):
    with Session.begin() as db:
        node = db.get(Node, node_id, with_for_update=True)
        if not node:
            raise HTTPException(404, 'Node not found')
        node.name = body.name
        node.name_customized = True
        return node_dict(node, request)


@app.patch('/api/nodes/{node_id}/maintenance')
def maintenance(node_id: str, body: Maintenance, request: Request):
    with Session.begin() as db:
        node = db.get(Node, node_id, with_for_update=True)
        if not node:
            raise HTTPException(404, 'Node not found')
        if node.auth_password_hash and get_node_unlock_expiry(request, node) is None:
            raise HTTPException(403, '請先解鎖主機，再切換接單狀態。', headers={'X-Host-Auth-Required': 'true'})
        changed = node.maintenance != body.enabled
        node.maintenance = body.enabled
        if changed:
            db.add(HardwareEvent(
                recorded_at=now(),
                node_id=node.id,
                node_name=node.name,
                gpu_index=None,
                severity='info',
                event_type='maintenance_on' if body.enabled else 'maintenance_off',
                message=f"主機 {node.name} 已{'進入維護模式（暫停接單）' if body.enabled else '解除維護模式（恢復接單）'}。",
                acknowledged=True,
                simulated=node.mode == 'demo',
            ))
        return node_dict(node, request)


@app.patch('/api/nodes/{node_id}/default-runtime')
def default_runtime(node_id: str, body: RuntimePreference, request: Request):
    with Session.begin() as db:
        node = db.get(Node, node_id, with_for_update=True)
        if not node:
            raise HTTPException(404, 'Node not found')
        node.default_runtime = body.runtime
        return node_dict(node, request)


@app.patch('/api/nodes/{node_id}/model-aliases')
def update_model_alias(node_id: str, body: ModelAliasUpdate, request: Request):
    provider = body.model.split(':', 1)[0] if ':' in body.model else ''
    if provider not in ('ollama', 'lmstudio', 'comfyui', 'vllm', 'llamacpp') or not body.model.split(':', 1)[1].strip():
        raise HTTPException(422, 'Unsupported model identifier')
    with Session.begin() as db:
        node = db.get(Node, node_id, with_for_update=True)
        if not node:
            raise HTTPException(404, 'Node not found')
        aliases = dict(node.model_aliases or {})
        cleaned = body.alias.strip()
        if cleaned:
            aliases[body.model] = cleaned
        else:
            aliases.pop(body.model, None)
        node.model_aliases = aliases
        return node_dict(node, request)


@app.patch('/api/nodes/{node_id}/model-notes')
def update_model_note(node_id: str, body: ModelNoteUpdate, request: Request):
    provider = body.model.split(':', 1)[0] if ':' in body.model else ''
    if provider not in ('ollama', 'lmstudio', 'comfyui', 'vllm', 'llamacpp') or not body.model.split(':', 1)[1].strip():
        raise HTTPException(422, 'Unsupported model identifier')
    if body.tags is not None and any(len(tag) > 40 for tag in body.tags):
        raise HTTPException(422, 'Tag too long')
    with Session.begin() as db:
        node = db.get(Node, node_id, with_for_update=True)
        if not node:
            raise HTTPException(404, 'Node not found')
        notes = dict(node.model_notes or {})
        note: dict = {}
        if not body.reset:
            if body.summary is not None:
                note['summary'] = body.summary.strip()
            if body.tags is not None:
                note['tags'] = list(dict.fromkeys(t.strip() for t in body.tags if t.strip()))
        if note:
            notes[body.model] = note
        else:
            notes.pop(body.model, None)
        node.model_notes = notes
        return node_dict(node, request)


@app.patch('/api/nodes/{node_id}/hidden-models')
def update_hidden_models(node_id: str, body: HiddenModelsUpdate, request: Request):
    def valid_model_id(mid: str) -> bool:
        if not isinstance(mid, str) or len(mid) > 100 or ':' not in mid:
            return False
        provider, rest = mid.split(':', 1)
        return provider in ('ollama', 'lmstudio', 'comfyui', 'vllm', 'llamacpp') and bool(rest.strip())

    if any(not valid_model_id(m) for m in body.hide + body.unhide):
        raise HTTPException(422, 'Unsupported model identifier')
    with Session.begin() as db:
        node = db.get(Node, node_id, with_for_update=True)
        if not node:
            raise HTTPException(404, 'Node not found')
        current = set(node.hidden_models or [])
        current.update(body.hide)
        current.difference_update(body.unhide)
        node.hidden_models = sorted(current)
        return node_dict(node, request)


class StorageDelete(BaseModel):
    entry_id: str = Field(min_length=1, max_length=200)


def storage_snapshot(node):
    if node.connection_host:
        try:
            snapshot = ssh_telemetry.model_storage(node.id)
        except (TelemetryError, OSError, ValueError) as exc:
            snapshot = {'entries': [], 'warnings': [str(exc)]}
    else:
        snapshot = dict(node.metrics.get('model_storage') or {'entries': [], 'warnings': ['Update the native host agent to inspect model files.']})
    entries = [dict(entry) for entry in snapshot.get('entries', [])]
    for model in node.model_catalog or []:
        if model.get('runtime') == 'ollama':
            entries.append(dict(id=model['id'], name=model.get('name', model['id']), provider='ollama',
                kind='ollama', size_bytes=model.get('size_bytes'), on_system_disk=None))
    metrics = node_dict(node)['metrics']
    for entry in entries:
        entry['deletable'] = 'storage.delete' in (node.capabilities or [])
        entry['delete_reason'] = ''
        try:
            from .model_storage import require_idle
            require_idle(entry['provider'], metrics)
        except RuntimeError as exc:
            entry['deletable'] = False
            entry['delete_reason'] = str(exc)
    entries.sort(key=lambda e: e.get('allocated_bytes', e.get('size_bytes')) or 0, reverse=True)
    return {**snapshot, 'entries': entries, 'warnings': snapshot.get('warnings', []),
            'disk': snapshot.get('disk') or {k: metrics.get(k) for k in ('disk_total_bytes', 'disk_used_bytes', 'disk_free_bytes')}}


@app.get('/api/nodes/{node_id}/storage')
def get_model_storage(node_id: str):
    with Session() as db:
        node = db.get(Node, node_id)
        if not node:
            raise HTTPException(404, 'Node not found')
        return storage_snapshot(node)


@app.post('/api/nodes/{node_id}/storage/deletions', status_code=201)
def delete_stored_model(node_id: str, body: StorageDelete, request: Request):
    with Session.begin() as db:
        node = db.get(Node, node_id, with_for_update=True)
        if not node:
            raise HTTPException(404, 'Node not found')
        if node.auth_password_hash and get_node_unlock_expiry(request, node) is None:
            raise HTTPException(403, '請先解鎖主機，再刪除模型。', headers={'X-Host-Auth-Required': 'true'})
        if node.mode != 'host' or node.maintenance or node.last_seen < now() - timedelta(seconds=20):
            raise HTTPException(409, '主機目前無法操作。')
        pending = db.scalar(select(Job.id).where(
            or_(Job.node_id == node_id, Job.parameters['target_node_id'].as_string() == node_id),
            Job.status.in_(('queued', *ACTIVE))).limit(1))
        if pending:
            raise HTTPException(409, '主機仍有排隊、執行中或待確認的工作，請等待完成。')
        entry = next((e for e in storage_snapshot(node)['entries'] if e['id'] == body.entry_id), None)
        if not entry or not entry['deletable']:
            raise HTTPException(409, entry.get('delete_reason') if entry else '模型已變更，請重新整理。')
        model = entry['id'] if entry['kind'] == 'ollama' else 'storage:' + entry['id']
        job = Job(name=('刪除磁碟模型 ' + entry['name'])[:120], source='storage-control', model=model,
            priority=10, parameters={'model_action': 'delete', 'storage_delete': entry,
                                    'target_node_id': node_id})
        db.add(job)
        db.flush()
        record(db, job, '已確認刪除模型檔案，等待指定主機執行。')
        return public_job_dict(job)


@app.post('/api/agent/jobs/{job_id}/storage-delete', dependencies=[Depends(agent_auth)])
def execute_remote_storage_delete(job_id: str, body: Report):
    from .model_storage import require_idle
    with Session.begin() as db:
        job = db.get(Job, job_id, with_for_update=True)
        if (not job or job.node_id != body.node_id or job.attempt_id != body.attempt_id
                or job.status != 'running' or not job.lease_until or job.lease_until < now()
                or not job.parameters.get('storage_delete')):
            raise HTTPException(409, 'Storage deletion attempt is no longer active.')
        node = db.get(Node, job.node_id, with_for_update=True)
        if not node or not node.connection_host:
            raise HTTPException(409, 'Remote host required.')
        entry = job.parameters['storage_delete']
        if entry.get('kind') != 'file':
            raise HTTPException(422, 'File deletion required.')
        if (job.runtime_state or {}).get('storage_deleted'):
            return job.runtime_state['storage_deleted']
        try:
            require_idle(entry['provider'], node_dict(node)['metrics'])
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        try:
            result = ssh_telemetry.model_storage(node.id, entry['id'])
        except (TelemetryError, OSError, ValueError) as exc:
            raise HTTPException(502, 'Remote deletion could not be confirmed. Refresh storage inventory.') from exc
        job.runtime_state = {**(job.runtime_state or {}), 'storage_deleted': result}
        return result


@app.get('/api/overview')
def overview():
    with Session() as db:
        counts = dict(db.execute(select(Job.status, func.count()).group_by(Job.status)).all())
        online = select(func.count()).select_from(Node).where(Node.last_seen >= now() - timedelta(seconds=20), Node.maintenance.is_(False))
        if os.getenv('ENABLE_DEMO', 'true').lower() != 'true':
            online = online.where(Node.mode != 'demo')
        return {'jobs': counts, 'total': sum(counts.values()), 'online_nodes': db.scalar(online)}


@app.post('/api/nodes/{node_id}/model-actions', status_code=201)
def model_action(node_id: str, body: ModelAction, request: Request):
    with Session.begin() as db:
        node = db.get(Node, node_id, with_for_update=True)
        if not node:
            raise HTTPException(404, 'Node not found')
        if node.auth_password_hash and get_node_unlock_expiry(request, node) is None:
            raise HTTPException(
                403,
                '此主機已啟用操作密碼保護，請先驗證密碼以解鎖模型操作。',
                headers={'X-Host-Auth-Required': 'true'},
            )
        provider = body.model.split(':', 1)[0]
        if provider in ('vllm', 'llamacpp'):
            raise HTTPException(
                400,
                'vLLM and llama-server manage model lifecycle at server startup; dynamic load/unload is not supported (vLLM 與 llama-server 於啟動時管理模型，不支援動態載入/卸載)。',
            )
        if provider not in ('ollama', 'lmstudio', 'comfyui'):
            raise HTTPException(422, 'Unsupported runtime')
        if node.mode != 'host' or provider + '.model_control' not in node.capabilities:
            raise HTTPException(409, '請更新主機 Agent 以支援模型載入與卸載。')
        if node.maintenance or node.last_seen < now() - timedelta(seconds=20):
            raise HTTPException(409, '主機目前離線或停止接單，無法操作模型。')
        if provider == 'comfyui':
            if node.metrics.get('comfyui', {}).get('status') != 'online':
                raise HTTPException(409, '尚未連線至 ComfyUI 服務，無法操作模型。')
            installed = {m['id'] for m in node.model_catalog if m.get('runtime') == 'comfyui'}
            if body.action == 'load' and body.model not in installed:
                raise HTTPException(422, '請選擇此主機 ComfyUI 可載入的模型。')
            if body.action == 'unload' and body.model != 'comfyui:*' and body.model not in installed:
                raise HTTPException(422, '請選擇有效的 ComfyUI 模型或卸載全部快取。')
        else:
            if node.metrics.get(provider, {}).get('loaded_models_status') != 'online':
                raise HTTPException(409, '尚未取得執行器狀態，請等待 Agent 更新。')
            loaded = node.metrics.get(provider, {}).get('loaded_models') or []
            installed = {m['id'] for m in node.model_catalog}
            resident = {provider + ':' + m['name'] for m in loaded}
            if body.model not in (installed if body.action == 'load' else installed | resident):
                raise HTTPException(422, '請選擇此主機已安裝或已載入的模型。')
        normalized_gpus = None
        if body.gpu_indices is not None:
            if body.action != 'load':
                raise HTTPException(422, '只有載入模型時可以指定 GPU。')
            if provider == 'ollama':
                raise HTTPException(422, 'Ollama 目前的連線方式不支援逐模型指定 GPU。')
            if provider == 'comfyui':
                if node.metrics.get('comfyui', {}).get('gpu_placement_supported') is False:
                    raise HTTPException(409, '此 ComfyUI 服務不支援指定目標 GPU。')
                if len(body.gpu_indices) != 1:
                    raise HTTPException(422, 'ComfyUI 單一模型僅支援指定一張 GPU。')
            if provider == 'lmstudio' and node.metrics.get('lmstudio', {}).get('gpu_placement_supported') is False:
                raise HTTPException(409, 'LM Studio SDK 尚未就緒，暫時無法指定 GPU 載入。')
            if not body.gpu_indices or any(i < 0 for i in body.gpu_indices) or len(set(body.gpu_indices)) != len(body.gpu_indices):
                raise HTTPException(422, '請選擇有效的 GPU 編號。')
            host_gpus = {g.get('index') for g in node.metrics.get('gpus', []) if isinstance(g.get('index'), int)}
            if not host_gpus or any(i not in host_gpus for i in body.gpu_indices):
                raise HTTPException(422, '指定的 GPU 編號不在此主機的可用裝置清單中。')
            normalized_gpus = sorted(body.gpu_indices)
        if body.replace and (body.action != 'load' or provider not in ('lmstudio', 'comfyui')):
            raise HTTPException(422, '只有 LM Studio 或 ComfyUI 載入模型時可以切換配置。')
        cleaned_load_config = body.load_config.model_dump(exclude_none=True) if body.load_config else {}
        if cleaned_load_config and (body.action != 'load' or provider != 'lmstudio'):
            raise HTTPException(422, '只有 LM Studio 載入模型時可以設定載入參數。')
        if (body.weight_dtype or body.clip_device) and (body.action != 'load' or provider != 'comfyui'):
            raise HTTPException(422, '只有 ComfyUI 載入模型時可以設定 weight_dtype 或 clip_device。')
        pending = db.scalars(select(Job).where(or_(Job.node_id == node_id, Job.parameters['target_node_id'].as_string() == node_id), Job.status.in_(('queued', *ACTIVE)))).all()
        if any(j.status in ACTIVE or j.parameters.get('model_action') for j in pending):
            raise HTTPException(409, '主機有執行中或待確認的工作，請等待完成後操作模型。')
        raw_short = 'ComfyUI 快取' if body.model == 'comfyui:*' else body.model.split(':', 1)[1]
        short_model = (node.model_aliases or {}).get(body.model) or raw_short
        gpu_suffix = f"（{'、'.join(f'GPU {i:02d}' for i in normalized_gpus)}）" if normalized_gpus is not None else ('（自動分配）' if body.replace and provider == 'lmstudio' else '')
        ctx_suffix = f" · ctx {cleaned_load_config['context_length']}" if cleaned_load_config.get('context_length') else ''
        comfy_suffix = f" · {body.weight_dtype}" if (provider == 'comfyui' and body.weight_dtype and body.weight_dtype != 'default') else ''
        job_title = f"{'切換 GPU 載入' if (body.replace and provider == 'lmstudio' and not cleaned_load_config) else ('套用參數載入' if (cleaned_load_config and body.replace) else ('載入' if body.action == 'load' else '卸載'))} {short_model}{gpu_suffix}{ctx_suffix}{comfy_suffix}"
        params = {'model_action': body.action, 'target_node_id': node_id}
        if normalized_gpus is not None:
            params['gpu_indices'] = normalized_gpus
        if body.replace:
            params['replace'] = True
        if cleaned_load_config:
            params['load_config'] = cleaned_load_config
        cleaned_clip_type = (body.clip_type or '').strip()
        if cleaned_clip_type and provider == 'comfyui' and body.action == 'load':
            params['clip_type'] = cleaned_clip_type
        if body.clip_device and provider == 'comfyui' and body.action == 'load':
            params['clip_device'] = body.clip_device
        if body.weight_dtype and provider == 'comfyui' and body.action == 'load':
            params['weight_dtype'] = body.weight_dtype
        job_source = (body.source or '').strip() or 'model-control'
        job = Job(name=job_title[:120],
                  source=job_source, model=body.model, priority=10,
                  parameters=params)
        db.add(job)
        db.flush()
        record(db, job, f'已請求模型{body.action}{gpu_suffix}{ctx_suffix}{comfy_suffix}，等待指定主機 Agent。')
        return public_job_dict(job)


@app.get('/api/jobs')
def jobs(limit: int = 100, status: str | None = None, source: str | None = None):
    with Session() as db:
        stmt = select(Job)
        if status:
            stmt = stmt.where(Job.status == status)
        if source:
            stmt = stmt.where(Job.source == source)
        stmt = stmt.order_by(Job.created_at.desc()).limit(max(1, min(limit, 500)))
        return [public_job_dict(j) for j in db.scalars(stmt)]


@app.post('/api/jobs', status_code=201)
def create_job(body: JobInput):
    catalog = {m['id']: m for m in models()}
    is_comfy = body.model.startswith('comfyui:') or body.task_type in ('image_generate', 'comfy_workflow')
    candidate_models: list[str] = []
    resolved_model = body.model
    if is_comfy:
        is_workflow = body.model == 'comfyui:workflow' or body.task_type == 'comfy_workflow' or bool(body.workflow)
        if body.model not in ('comfyui:workflow', 'comfyui:auto'):
            if body.model not in catalog:
                raise HTTPException(422, 'Unknown ComfyUI model; select one from /api/models')
            if catalog[body.model].get('model_type') not in ('checkpoint', 'diffusion', 'diffusion_gguf'):
                raise HTTPException(422, '此 ComfyUI 模型僅提供預載，請選擇 Checkpoint / Diffusion / GGUF 模型或自訂 Workflow。')
        if is_workflow:
            if not isinstance(body.workflow, dict) or not body.workflow:
                raise HTTPException(422, 'A non-empty ComfyUI workflow object is required')
        elif not body.prompt.strip():
            raise HTTPException(422, 'A prompt is required for ComfyUI image generation')
        cleaned_fallbacks: list[str] = []
    else:
        if body.model not in catalog:
            req = body.model.strip()
            if req.lower() == 'auto':
                matched_specs = [
                    m for m in catalog.values()
                    if m.get('available')
                    and not m.get('hidden')
                    and m.get('id') != 'demo.progress'
                    and m.get('runtime') in ('ollama', 'lmstudio', 'vllm', 'llamacpp')
                    and m.get('model_type', 'llm') == 'llm'
                ]
            else:
                req_norm = normalize_model_key(req)
                matched_specs = [
                    m for m in catalog.values()
                    if m.get('runtime') in ('ollama', 'lmstudio', 'vllm', 'llamacpp')
                    and m.get('model_type', 'llm') == 'llm'
                    and (
                        req in {m.get('name'), m.get('display_name'), m.get('runtime_model')}
                        or (req_norm and normalize_model_key(m.get('id')) == req_norm)
                    )
                ]
            if not matched_specs:
                raise HTTPException(422, 'Unknown model; select one from /api/models')
            candidate_models = [m['id'] for m in matched_specs]
            with Session() as db:
                resolved_model = pick_best_candidate_model(
                    db,
                    candidate_models,
                    source=body.source,
                    preferred_node_id=body.preferred_node_id.strip() if body.preferred_node_id else None,
                )
        if catalog[resolved_model].get('runtime') not in ('demo', 'ollama', 'lmstudio', 'vllm', 'llamacpp'):
            raise HTTPException(422, 'Unsupported runtime for text inference')
        if catalog[resolved_model].get('model_type', 'llm') != 'llm':
            raise HTTPException(422, '此模型不支援文字推論，僅提供載入與卸載。')
        if resolved_model != 'demo.progress' and not body.prompt.strip():
            raise HTTPException(422, 'A prompt is required for real inference')
        cleaned_fallbacks = []
        if body.fallback_models:
            for fb in body.fallback_models:
                fb_id = fb.strip()
                if not fb_id or fb_id == resolved_model or fb_id in cleaned_fallbacks:
                    continue
                if fb_id not in catalog:
                    raise HTTPException(422, f'Unknown fallback model: {fb_id}')
                if catalog[fb_id].get('model_type', 'llm') != 'llm':
                    raise HTTPException(422, f'備援模型 {fb_id} 不支援文字推論。')
                cleaned_fallbacks.append(fb_id)

    rejection_reason: str | None = None
    with Session.begin() as db:
        allowed, reason = check_admission(
            db,
            source=body.source,
            model=resolved_model,
            sla_class=body.sla_class or 'standard',
            job_name=body.name,
        )
        if not allowed:
            rejection_reason = reason
        else:
            fields = {
                'name': body.name,
                'source': body.source,
                'model': resolved_model,
                'priority': body.priority,
                'steps': body.steps,
            }
            if is_comfy:
                is_workflow = body.model == 'comfyui:workflow' or body.task_type == 'comfy_workflow' or bool(body.workflow)
                params: dict = {
                    'task_type': 'comfy_workflow' if is_workflow else 'image_generate',
                }
                if is_workflow:
                    params['workflow'] = body.workflow
                    if body.prompt.strip():
                        params['prompt'] = body.prompt.strip()
                    if isinstance(body.overrides, dict) and body.overrides:
                        params['overrides'] = body.overrides
                else:
                    params['prompt'] = body.prompt.strip()
                    spec_type = catalog.get(body.model, {}).get('model_type')
                    if spec_type in ('checkpoint', 'diffusion', 'diffusion_gguf'):
                        params['model_type'] = spec_type
                    if body.negative_prompt is not None and body.negative_prompt.strip():
                        params['negative_prompt'] = body.negative_prompt.strip()
                    params['width'] = max(256, min(2048, int(round((body.width or 1024) / 8.0) * 8)))
                    params['height'] = max(256, min(2048, int(round((body.height or 1024) / 8.0) * 8)))
                    params['steps'] = body.steps
                    params['cfg'] = body.cfg if body.cfg is not None else 7.0
                    params['batch_size'] = body.batch_size or 1
                    if body.seed is not None:
                        params['seed'] = body.seed
                    if body.sampler_name and body.sampler_name.strip():
                        params['sampler_name'] = body.sampler_name.strip()
                    if body.scheduler and body.scheduler.strip():
                        params['scheduler'] = body.scheduler.strip()
                    if body.denoise is not None:
                        params['denoise'] = body.denoise
                    if body.weight_dtype:
                        params['weight_dtype'] = body.weight_dtype
                    if body.clip_name and body.clip_name.strip():
                        params['clip_name'] = body.clip_name.strip()
                    if body.clip_type and body.clip_type.strip():
                        params['clip_type'] = body.clip_type.strip()
                    if body.vae_name and body.vae_name.strip():
                        params['vae_name'] = body.vae_name.strip()
                    if body.lora_name and body.lora_name.strip():
                        params['lora_name'] = body.lora_name.strip()
                        if body.lora_strength_model is not None:
                            params['lora_strength_model'] = body.lora_strength_model
                            params['strength_model'] = body.lora_strength_model
                        if body.lora_strength_clip is not None:
                            params['lora_strength_clip'] = body.lora_strength_clip
                            params['strength_clip'] = body.lora_strength_clip
                    if body.gpu_index is not None:
                        params['gpu_index'] = body.gpu_index
                    if body.input_image and body.input_image.strip():
                        params['input_image'] = body.input_image.strip()
            else:
                params = {'prompt': body.prompt, 'max_tokens': body.max_tokens}
                if body.system_prompt is not None:
                    params['system_prompt'] = body.system_prompt
                if body.temperature is not None:
                    params['temperature'] = body.temperature
                if body.top_p is not None:
                    params['top_p'] = body.top_p
                if body.top_k is not None:
                    params['top_k'] = body.top_k
                if body.min_p is not None:
                    params['min_p'] = body.min_p
                if body.repeat_penalty is not None:
                    params['repeat_penalty'] = body.repeat_penalty
                if body.presence_penalty is not None:
                    params['presence_penalty'] = body.presence_penalty
                if body.frequency_penalty is not None:
                    params['frequency_penalty'] = body.frequency_penalty
                if body.seed is not None:
                    params['seed'] = body.seed
                if body.stop is not None:
                    params['stop'] = body.stop
                if body.num_ctx is not None:
                    params['num_ctx'] = body.num_ctx
                if body.reasoning_effort is not None:
                    params['reasoning_effort'] = body.reasoning_effort
                if body.think is not None:
                    params['think'] = body.think
            if body.sla_class is not None:
                params['sla_class'] = body.sla_class
            if body.deadline_seconds is not None:
                params['deadline_seconds'] = body.deadline_seconds
            if body.preferred_node_id and body.preferred_node_id.strip():
                params['preferred_node_id'] = body.preferred_node_id.strip()
            if len(candidate_models) > 1:
                params['candidate_models'] = candidate_models
                params['requested_model'] = body.model.strip()
            if cleaned_fallbacks:
                params['fallback_models'] = cleaned_fallbacks
            if body.allow_defer is not None:
                params['allow_defer'] = body.allow_defer
            if body.session_id and body.session_id.strip():
                params['session_id'] = body.session_id.strip()
            if not is_comfy:
                cache_keys = compute_cache_routing_keys(params)
                if cache_keys.get('session_hash') or cache_keys.get('prefix_hashes'):
                    params['cache_routing'] = cache_keys
            job = Job(**fields, parameters=params)
            db.add(job)
            db.flush()
            sla_note = f'（SLA={body.sla_class}）' if body.sla_class else ''
            record(db, job, f'任務已建立{sla_note}，交由動態排程引擎分配主機。')
            return public_job_dict(job)
    raise HTTPException(429, rejection_reason or 'Queue admission quota exceeded for this service')


@app.get('/api/jobs/{job_id}')
def get_job(job_id: str):
    with Session() as db:
        job = db.get(Job, job_id)
        if not job:
            raise HTTPException(404, 'Job not found')
        return {**public_job_dict(job), 'events': [encode(e) for e in db.scalars(select(Event).where(Event.job_id == job_id).order_by(Event.id))]}


@app.post('/api/jobs/{job_id}/cancel')
def cancel(job_id: str):
    webhook_url: str | None = None
    webhook_secret: str | None = None
    result_snapshot: dict
    with Session.begin() as db:
        job = db.get(Job, job_id, with_for_update=True)
        if not job:
            raise HTTPException(404, 'Job not found')
        became_cancelled = False
        if job.status == 'queued':
            job.cancel_requested = True
            job.status = 'cancelled'
            job.finished_at = now()
            record(db, job, '已取消排隊任務。')
            became_cancelled = True
        elif job.status in ('running', 'unknown'):
            if job.parameters.get('model_action'):
                raise HTTPException(409, '模型操作已送出，必須等待執行器確認完成。')
            job.cancel_requested = True
            job.status = 'cancelling'
            record(db, job, '已請求取消，等待 Agent 確認停止。')
        result_snapshot = public_job_dict(job)
        if became_cancelled and isinstance(job.parameters, dict):
            webhook_url = job.parameters.get('webhook_url')
            webhook_secret = job.parameters.get('webhook_secret')
    if webhook_url:
        schedule_webhook_delivery(result_snapshot, webhook_url, webhook_secret)
    return result_snapshot


@app.get('/api/jobs/{job_id}/explain')
def explain_wait(job_id: str):
    """A snapshot of dynamic scheduling scores and constraints, not an execution time guarantee."""
    with Session.begin() as db:
        result = explain_job_scheduling(db, job_id)
        if result is None:
            raise HTTPException(404, 'Job not found')
        return result


@app.post('/api/jobs/{job_id}/retry', status_code=201)
def retry(job_id: str):
    with Session.begin() as db:
        old = db.get(Job, job_id, with_for_update=True)
        if not old:
            raise HTTPException(404, 'Job not found')
        if old.status not in ('failed', 'cancelled'):
            raise HTTPException(409, 'Only confirmed failed or cancelled jobs may be retried')
        if old.parameters.get('model_action'):
            raise HTTPException(409, '請從模型管理重新提交操作，以重新檢查主機狀態。')
        job = Job(name=old.name, source=old.source, model=old.model, priority=old.priority, steps=old.steps, parameters=dict(old.parameters))
        db.add(job)
        db.flush()
        record(db, job, f'重新建立自任務 {old.id}。')
        return public_job_dict(job)


@app.get('/api/artifacts/{artifact_id}')
def get_artifact(artifact_id: str):
    with Session() as db:
        art = db.get(JobArtifact, artifact_id)
        if not art:
            raise HTTPException(404, 'Artifact not found')
        storage_path = art.storage_path
        mime_type = art.mime_type
        filename = art.filename
    try:
        raw = load_artifact_bytes(storage_path)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(404, 'Artifact file not found') from exc
    return Response(
        content=raw,
        media_type=mime_type,
        headers={
            'Cache-Control': 'private, max-age=3600',
            'Content-Disposition': f'inline; filename="{filename}"',
        },
    )


@app.put('/api/agent/nodes/{node_id}', dependencies=[Depends(agent_auth)])
def heartbeat(node_id: str, body: Heartbeat):
    if len(node_id) > 100 or not node_id:
        raise HTTPException(422, 'Invalid node ID')
    with Session.begin() as db:
        existing = db.get(Node, node_id, with_for_update=True)
        if existing and bool(existing.connection_host) != bool(body.metrics.get('remote')):
            raise HTTPException(409, '主機識別名稱已由另一種連線方式使用。')
        ts = now()
        values = dict(id=node_id, **body.model_dump(), last_seen=ts, maintenance=False)
        if existing and existing.name_customized:
            values['name'] = existing.name
        if existing and existing.connection_host:
            values['metrics'] = ssh_telemetry.overlay(node_id, values['metrics'])
        update = {k: v for k, v in values.items() if k not in ('id', 'maintenance')}
        db.execute(insert(Node).values(**values).on_conflict_do_update(index_elements=['id'], set_=update))
        record_power_sample(db, node_id=node_id, node_name=values['name'], mode=body.mode, metrics=values['metrics'], recorded_at=ts)
        record_hardware_sample(db, node_id=node_id, node_name=values['name'], mode=body.mode, metrics=values['metrics'], recorded_at=ts)
    return {'ok': True}


@app.get('/api/energy/analytics')
def energy_analytics(
    range: Literal['1h', '6h', '24h', '7d', '30d', '90d', 'all'] = '24h',
    node_id: str | None = None,
    include_simulated: bool = False,
):
    with Session.begin() as db:
        return compute_energy_analytics(db, range_key=range, node_id=node_id or None, include_simulated=include_simulated)


@app.get('/api/energy/presets')
def get_energy_presets():
    return {'presets': list_tariff_presets()}


@app.get('/api/energy/tariff')
def get_energy_tariff():
    with Session.begin() as db:
        return encode(get_or_create_tariff(db))


@app.put('/api/energy/tariff')
def update_energy_tariff(body: TariffUpdate):
    with Session.begin() as db:
        tariff = get_or_create_tariff(db)
        if body.apply_preset:
            for field, value in TARIFF_PRESETS[body.apply_preset]['settings'].items():
                setattr(tariff, field, value)
        updates = body.model_dump(exclude_unset=True, exclude={'apply_preset'})
        for field, value in updates.items():
            setattr(tariff, field, value)
        tariff.updated_at = now()
        db.flush()
        return encode(tariff)


@app.get('/api/energy/bills')
def list_energy_bills():
    with Session() as db:
        bills = db.scalars(select(ElectricityBill).order_by(ElectricityBill.billing_date.desc(), ElectricityBill.created_at.desc())).all()
        return [encode(b) for b in bills]


@app.post('/api/energy/bills', status_code=201)
def create_energy_bill(body: BillInput):
    with Session.begin() as db:
        bill = ElectricityBill(**body.model_dump())
        db.add(bill)
        db.flush()
        return encode(bill)


@app.put('/api/energy/bills/{bill_id}')
def update_energy_bill(bill_id: str, body: BillInput):
    with Session.begin() as db:
        bill = db.get(ElectricityBill, bill_id, with_for_update=True)
        if not bill:
            raise HTTPException(404, 'Bill record not found')
        for field, value in body.model_dump().items():
            setattr(bill, field, value)
        db.flush()
        return encode(bill)


@app.delete('/api/energy/bills/{bill_id}')
def delete_energy_bill(bill_id: str):
    with Session.begin() as db:
        bill = db.get(ElectricityBill, bill_id, with_for_update=True)
        if not bill:
            raise HTTPException(404, 'Bill record not found')
        db.delete(bill)
        return {'ok': True, 'id': bill_id}


@app.get('/api/energy/export')
def export_energy(
    target: Literal['timeseries', 'bills', 'gpu'] = 'timeseries',
    range: Literal['1h', '6h', '24h', '7d', '30d', '90d', 'all'] = '24h',
    node_id: str | None = None,
    include_simulated: bool = False,
):
    with Session.begin() as db:
        csv_text, filename = export_energy_csv(
            db, target=target, range_key=range, node_id=node_id or None, include_simulated=include_simulated
        )
    return Response(
        content=csv_text.encode('utf-8'),
        media_type='text/csv; charset=utf-8',
        headers={'Content-Disposition': f'attachment; filename="{filename}"'},
    )


@app.get('/api/hardware/analytics')
def hardware_analytics(
    range: Literal['1h', '6h', '24h', '7d', '30d', '90d', 'all'] = '24h',
    node_id: str | None = None,
    gpu_index: int | None = None,
    include_simulated: bool = False,
):
    with Session.begin() as db:
        return compute_hardware_analytics(
            db,
            range_key=range,
            node_id=node_id or None,
            gpu_index=gpu_index,
            include_simulated=include_simulated,
        )


@app.get('/api/hardware/events')
def list_hardware_events(
    limit: int = 100,
    node_id: str | None = None,
    severity: Literal['info', 'warning', 'critical'] | None = None,
    include_simulated: bool = False,
):
    with Session() as db:
        stmt = select(HardwareEvent).order_by(HardwareEvent.recorded_at.desc()).limit(max(1, min(limit, 500)))
        if node_id:
            stmt = stmt.where(HardwareEvent.node_id == node_id)
        if severity:
            stmt = stmt.where(HardwareEvent.severity == severity)
        if not include_simulated:
            stmt = stmt.where(HardwareEvent.simulated.is_(False))
        return [encode(e) for e in db.scalars(stmt).all()]


@app.post('/api/hardware/events', status_code=201)
def create_hardware_event(body: HardwareEventInput):
    with Session.begin() as db:
        node = db.get(Node, body.node_id)
        node_name = node.name if node else body.node_id
        ev = HardwareEvent(
            recorded_at=now(),
            node_id=body.node_id,
            node_name=node_name,
            gpu_index=body.gpu_index,
            severity=body.severity,
            event_type=body.event_type.strip(),
            message=body.message.strip(),
            acknowledged=body.severity == 'info',
            simulated=bool(node and node.mode == 'demo'),
        )
        db.add(ev)
        db.flush()
        return encode(ev)


@app.patch('/api/hardware/events/{event_id}/ack')
def ack_hardware_event(event_id: str, body: HardwareEventAck):
    with Session.begin() as db:
        ev = db.get(HardwareEvent, event_id, with_for_update=True)
        if not ev:
            raise HTTPException(404, 'Hardware event not found')
        ev.acknowledged = body.acknowledged
        db.flush()
        return encode(ev)


@app.post('/api/hardware/events/ack-all')
def ack_all_hardware_events(node_id: str | None = None):
    with Session.begin() as db:
        stmt = select(HardwareEvent).where(HardwareEvent.acknowledged.is_(False))
        if node_id:
            stmt = stmt.where(HardwareEvent.node_id == node_id)
        rows = db.scalars(stmt).all()
        for ev in rows:
            ev.acknowledged = True
        return {'ok': True, 'acknowledged_count': len(rows)}


@app.delete('/api/hardware/events/{event_id}')
def delete_hardware_event(event_id: str):
    with Session.begin() as db:
        ev = db.get(HardwareEvent, event_id, with_for_update=True)
        if not ev:
            raise HTTPException(404, 'Hardware event not found')
        db.delete(ev)
        return {'ok': True, 'id': event_id}


@app.get('/api/hardware/export')
def export_hardware(
    target: Literal['timeseries', 'gpus', 'events'] = 'timeseries',
    range: Literal['1h', '6h', '24h', '7d', '30d', '90d', 'all'] = '24h',
    node_id: str | None = None,
    gpu_index: int | None = None,
    include_simulated: bool = False,
):
    with Session.begin() as db:
        csv_text, filename = export_hardware_csv(
            db,
            target=target,
            range_key=range,
            node_id=node_id or None,
            gpu_index=gpu_index,
            include_simulated=include_simulated,
        )
    return Response(
        content=csv_text.encode('utf-8'),
        media_type='text/csv; charset=utf-8',
        headers={'Content-Disposition': f'attachment; filename="{filename}"'},
    )


@app.get('/api/mcp/info')
def mcp_info():
    with Session() as db:
        tokens = db.scalars(select(McpToken)).all()
    active_tokens = sum(1 for t in tokens if t.revoked_at is None)
    total_requests = sum(int(t.request_count or 0) for t in tokens)
    static_key = bool(os.getenv('MCP_API_KEY', '').strip())
    require_auth_env = os.getenv('MCP_REQUIRE_AUTH', 'false').lower() == 'true'
    try:
        mcp_port = int(os.getenv('MCP_PORT', '8090'))
    except ValueError:
        mcp_port = 8090
    try:
        api_port = int(os.getenv('API_PORT', '8088'))
    except ValueError:
        api_port = 8088
    return {
        'protocol': 'streamable-http',
        'default_port': mcp_port,
        'api_port': api_port,
        'path': '/mcp',
        'auth_enabled': active_tokens > 0 or static_key or require_auth_env or web_auth.is_enabled(),
        'auth_enforced_by_tokens': active_tokens > 0,
        'auth_enforced_by_web_login': web_auth.is_enabled(),
        'static_api_key_configured': static_key,
        'require_auth_env': require_auth_env,
        'default_role': os.getenv('MCP_DEFAULT_ROLE', 'admin'),
        'active_tokens': active_tokens,
        'total_tokens': len(tokens),
        'total_requests': total_requests,
        'tools': TOOL_CATALOG,
        'resources': RESOURCE_CATALOG,
        'prompts': PROMPT_CATALOG,
        'api_endpoints': API_ENDPOINT_CATALOG,
        'api_base_paths': {'openai': '/v1', 'rest': '/api/v1'},
    }


@app.get('/api/mcp/tokens')
def list_mcp_tokens():
    with Session() as db:
        tokens = db.scalars(select(McpToken).order_by(McpToken.created_at.desc())).all()
        return [serialize_token(t) for t in tokens]


@app.post('/api/mcp/tokens', status_code=201)
def create_mcp_token(body: McpTokenCreate):
    raw, prefix, digest = generate_token(body.allowed_apis)
    with Session.begin() as db:
        tok = McpToken(
            name=body.name,
            source_tag=body.source_tag,
            role=body.role,
            allowed_apis=body.allowed_apis,
            token_prefix=prefix,
            token_hash=digest,
            notes=body.notes,
        )
        db.add(tok)
        db.flush()
        return {**serialize_token(tok), 'token': raw}


@app.post('/api/mcp/tokens/{token_id}/revoke')
def revoke_mcp_token(token_id: str):
    with Session.begin() as db:
        tok = db.get(McpToken, token_id, with_for_update=True)
        if not tok:
            raise HTTPException(404, 'MCP token not found')
        if tok.revoked_at is None:
            tok.revoked_at = now()
        db.flush()
        return serialize_token(tok)


@app.delete('/api/mcp/tokens/{token_id}')
def delete_mcp_token(token_id: str):
    with Session.begin() as db:
        tok = db.get(McpToken, token_id, with_for_update=True)
        if not tok:
            raise HTTPException(404, 'MCP token not found')
        db.delete(tok)
        return {'ok': True, 'id': token_id}


def active_token_exists(db) -> bool:
    return bool(db.scalar(select(McpToken.id).where(McpToken.revoked_at.is_(None)).limit(1)))


def client_auth_required(db) -> bool:
    """Token auth is mandatory once any token exists or the console itself is password protected."""
    return web_auth.is_enabled() or active_token_exists(db)


def find_api_token(db, raw: str) -> McpToken | None:
    return db.scalar(select(McpToken).where(McpToken.token_hash == hash_token(raw)))


def record_token_use(db, tok: McpToken) -> None:
    # Atomic increment: no SELECT ... FOR UPDATE, so concurrent requests on one token do not queue on a row lock.
    db.execute(
        update(McpToken)
        .where(McpToken.id == tok.id)
        .values(request_count=func.coalesce(McpToken.request_count, 0) + 1, last_used_at=now())
    )


@app.post('/api/mcp/tokens/verify', dependencies=[Depends(internal_auth)])
def verify_mcp_token(body: McpTokenVerify):
    raw = body.token.strip()
    with Session.begin() as db:
        if not raw:
            return {'valid': False, 'auth_required': client_auth_required(db)}
        tok = find_api_token(db, raw)
        if not tok:
            return {'valid': False, 'auth_required': client_auth_required(db), 'reason': 'invalid'}
        if tok.revoked_at is not None:
            return {'valid': False, 'auth_required': client_auth_required(db), 'reason': 'revoked'}
        allowed_apis = list(tok.allowed_apis or ['mcp', 'api'])
        if 'mcp' not in allowed_apis:
            return {'valid': False, 'auth_required': True, 'reason': 'protocol_not_allowed'}
        record_token_use(db, tok)
        return {
            'valid': True,
            'auth_required': True,
            'token_id': tok.id,
            'name': tok.name,
            'source_tag': tok.source_tag,
            'role': tok.role,
            'allowed_apis': allowed_apis,
        }


@app.get('/api/scheduler/policy')
def get_scheduler_policy():
    with Session.begin() as db:
        return serialize_policy(get_or_create_policy(db))


@app.put('/api/scheduler/policy')
def update_scheduler_policy(body: SchedulerPolicyUpdate):
    with Session.begin() as db:
        policy = get_or_create_policy(db)
        data = body.model_dump(exclude={'apply_preset'})
        if body.apply_preset and body.mode in POLICY_PRESETS:
            data.update(POLICY_PRESETS[body.mode]['weights'])
        for field, value in data.items():
            setattr(policy, field, value)
        policy.updated_at = now()
        db.flush()
        return serialize_policy(policy)


@app.get('/api/scheduler/state')
def get_scheduler_state(decision_limit: int = 30):
    with Session.begin() as db:
        return build_scheduler_state(db, decision_limit=decision_limit)


@app.get('/api/scheduler/decisions')
def list_scheduler_decisions(
    limit: int = 50,
    action: Literal['dispatch', 'yield', 'defer', 'reject', 'fallback'] | None = None,
    source: str | None = None,
    node_id: str | None = None,
):
    with Session() as db:
        stmt = select(SchedulerDecision).order_by(SchedulerDecision.recorded_at.desc(), SchedulerDecision.id.desc())
        if action:
            stmt = stmt.where(SchedulerDecision.action == action)
        if source:
            stmt = stmt.where(SchedulerDecision.source == source)
        if node_id:
            stmt = stmt.where(SchedulerDecision.selected_node_id == node_id)
        stmt = stmt.limit(max(1, min(limit, 300)))
        return [encode(d) for d in db.scalars(stmt).all()]


@app.post('/api/scheduler/simulate')
def simulate_scheduler(body: SchedulerSimulateInput):
    with Session.begin() as db:
        return simulate_dispatch(
            db,
            model=body.model,
            source=body.source,
            priority=body.priority,
            max_tokens=body.max_tokens,
            sla_class=body.sla_class,
            deadline_seconds=body.deadline_seconds,
            preferred_node_id=body.preferred_node_id.strip() if body.preferred_node_id else None,
            fallback_models=body.fallback_models,
            allow_defer=body.allow_defer,
            session_id=body.session_id.strip() if body.session_id else None,
            prompt_prefix=body.prompt_prefix,
        )


@app.post('/api/agent/nodes/{node_id}/claim', dependencies=[Depends(agent_auth)])
def claim(node_id: str):
    with Session.begin() as db:
        node = db.get(Node, node_id, with_for_update=True)
        if not node or node.maintenance or node.last_seen < now() - timedelta(seconds=20):
            return {'job': None}
        if node.connection_host:
            node.metrics = ssh_telemetry.overlay(node_id, node.metrics)
        if db.scalar(select(Job.id).where(Job.node_id == node_id, Job.status.in_(ACTIVE)).limit(1)):
            return {'job': None}
        picked = select_job_for_claim(db, node)
        if not picked:
            return {'job': None}
        job, dispatch_reason, decision_meta = picked
        job.status = 'running'
        job.node_id = node_id
        job.attempt_id = str(uuid4())
        job.started_at = now()
        job.lease_until = now() + timedelta(seconds=30)
        record(db, job, dispatch_reason)
        data = public_job_dict(job)
        data['scheduler_decision'] = decision_meta
        if not job.parameters.get('model_action'):
            last_control = db.scalar(select(Job).where(Job.node_id == node_id, Job.model == job.model, Job.status == 'completed', Job.parameters['model_action'].as_string().in_(('load', 'unload'))).order_by(Job.finished_at.desc(), Job.id).limit(1))
            data['keep_model_loaded'] = bool(last_control and last_control.parameters['model_action'] == 'load')
        return {'job': data}


@app.post('/api/agent/jobs/{job_id}/artifacts', status_code=201, dependencies=[Depends(agent_auth)])
def upload_agent_artifact(job_id: str, body: AgentArtifactUpload):
    try:
        raw_bytes = base64.b64decode(body.data_base64.strip(), validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(422, 'Invalid base64 artifact payload') from exc
    if not raw_bytes:
        raise HTTPException(422, 'Artifact payload is empty')

    artifact_id = str(uuid4())
    stored_path: str | None = None
    try:
        with Session.begin() as db:
            job = db.get(Job, job_id)
            if not job:
                raise HTTPException(404, 'Job not found')
            if job.node_id != body.node_id or job.attempt_id != body.attempt_id:
                raise HTTPException(409, 'Stale or mismatched execution attempt')
            try:
                meta = store_artifact_file(artifact_id, raw_bytes, body.filename, body.mime_type)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            stored_path = meta['storage_path']
            art = JobArtifact(
                id=artifact_id,
                job_id=job.id,
                filename=meta['filename'],
                mime_type=meta['mime_type'],
                size_bytes=meta['size_bytes'],
                width=meta['width'],
                height=meta['height'],
                sha256=meta['sha256'],
                storage_path=meta['storage_path'],
            )
            db.add(art)
            db.flush()
            return {
                'artifact_id': art.id,
                'job_id': art.job_id,
                'url': f'/api/artifacts/{art.id}',
                'api_url': f'/api/v1/artifacts/{art.id}',
                'filename': art.filename,
                'mime_type': art.mime_type,
                'size_bytes': art.size_bytes,
                'width': art.width,
                'height': art.height,
                'sha256': art.sha256,
            }
    except Exception:
        if stored_path is not None:
            delete_artifact_file(stored_path)
        raise


@app.post('/api/agent/jobs/{job_id}/report', dependencies=[Depends(agent_auth)])
def report(job_id: str, body: Report):
    webhook_url: str | None = None
    webhook_secret: str | None = None
    webhook_snapshot: dict | None = None
    should_refresh_ssh = False
    response_payload: dict
    with Session.begin() as db:
        job = db.get(Job, job_id, with_for_update=True)
        if not job:
            raise HTTPException(404, 'Job not found')
        if job.node_id != body.node_id or job.attempt_id != body.attempt_id:
            raise HTTPException(409, 'Stale or mismatched execution attempt')
        if job.status not in ACTIVE:
            return {'status': job.status, 'terminal': True}
        prev_status = job.status
        if body.runtime_state is not None:
            job.runtime_state = body.runtime_state
        if job.cancel_requested and body.status == 'running':
            job.status = 'cancelling'
            job.lease_until = now() + timedelta(seconds=30)
            return {'status': 'cancelling', 'terminal': False}
        # Cancellation wins over a completion arriving after the cancellation request.
        job.status = 'cancelled' if job.cancel_requested and body.status == 'completed' else body.status
        job.progress = max(job.progress, body.progress)
        job.lease_until = now() + timedelta(seconds=30)
        job.error = body.message if job.status in ('failed', 'unknown') else None
        if job.status in ('completed', 'cancelled', 'failed'):
            job.finished_at = now()
            job.lease_until = None
            job.result = body.result if job.status == 'completed' else None
            if job.status == 'completed':
                job.progress = 100
            record(db, job, body.message or f'任務狀態：{job.status}')
        elif body.message:
            record(db, job, body.message)
        should_notify = (
            job.status in ('completed', 'cancelled', 'failed')
            or (job.status == 'unknown' and prev_status != 'unknown')
        )
        if should_notify and isinstance(job.parameters, dict) and job.parameters.get('webhook_url'):
            webhook_url = job.parameters.get('webhook_url')
            webhook_secret = job.parameters.get('webhook_secret')
            webhook_snapshot = public_job_dict(job)
        if job.status in ('completed', 'cancelled', 'failed') and isinstance(job.parameters, dict) and (
            job.parameters.get('model_action') or job.parameters.get('resource_recovery')
        ):
            should_refresh_ssh = True
        response_payload = {'status': job.status, 'terminal': job.status not in ACTIVE}
    if should_refresh_ssh:
        ssh_telemetry.trigger_poll(body.node_id)
    if webhook_url and webhook_snapshot is not None:
        schedule_webhook_delivery(webhook_snapshot, webhook_url, webhook_secret)
    return response_payload


from .external_api import router as external_api_router

app.include_router(external_api_router)
