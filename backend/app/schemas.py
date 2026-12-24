"""Request/response models for the console and agent APIs."""
from datetime import date
from typing import Annotated, Literal, cast

from pydantic import BaseModel, Field, model_validator

from .energy import (
    CLOUD_REF_PRESETS,
    TARIFF_PRESETS,
)
from .mcp_auth import (
    AllowedApi,
    McpRole,
    normalize_allowed_apis,
    sanitize_source_tag,
)
from .models import (
    DEFAULT_TIERED_RATES,
    DEFAULT_TOU_SCHEDULE,
)


class JobChatMessage(BaseModel):
    role: Literal['system', 'user', 'assistant'] = 'user'
    content: str = Field(default='', max_length=32000)


class ExperimentTag(BaseModel):
    """Controlled-experiment labels kept in the scheduling record (no prompt content)."""
    id: str = Field(min_length=1, max_length=64, pattern=r'^[A-Za-z0-9_.:-]+$')
    request_id: str | None = Field(default=None, max_length=64, pattern=r'^[A-Za-z0-9_.:-]+$')
    scenario: str | None = Field(default=None, max_length=64, pattern=r'^[A-Za-z0-9_.:-]+$')
    arm: str | None = Field(default=None, max_length=32, pattern=r'^[A-Za-z0-9_.:-]+$')


class JobInput(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    source: str = Field(default='console', min_length=1, max_length=80)
    model: str = Field(default='demo.progress', min_length=1, max_length=100)
    priority: int = Field(default=0, ge=0, le=10)
    steps: int = Field(default=20, ge=1, le=150)
    prompt: str = Field(default='', max_length=32000)
    system_prompt: str | None = Field(default=None, max_length=16000)
    # Optional multi-turn conversation for text jobs; when set, runtimes use it instead of `prompt`.
    messages: list[JobChatMessage] | None = Field(default=None, max_length=200)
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
    draft_num_predict: int | None = Field(default=None, ge=0, le=32, strict=True)
    context_overflow: Literal['reject', 'truncate'] | None = None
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
    experiment: ExperimentTag | None = None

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
    disk_guard_pct: float = Field(default=95.0, ge=50.0, le=100.0, allow_inf_nan=False)
    disk_min_free_gb: float = Field(default=10.0, ge=0.0, le=2048.0, allow_inf_nan=False)
    protect_display_gpu: bool = True
    auto_resource_recovery: bool = True
    idle_cache_release_s: int = Field(default=300, ge=0, le=86400)
    recovery_idle_s: int = Field(default=30, ge=10, le=3600)
    recovery_cooldown_s: int = Field(default=60, ge=10, le=3600)
    comfyui_busy_penalty: float = Field(default=2.0, ge=0.0, le=10.0)
    defer_batch_on_peak_tariff: bool = False
    route_reservation_s: int = Field(default=8, ge=0, le=60)
    routing_margin: float = Field(default=1.0, ge=0.1, le=20.0)
    circuit_breaker_threshold: int = Field(default=3, ge=0, le=20)
    circuit_breaker_cooldown_s: int = Field(default=60, ge=5, le=3600)
    host_preference: Literal['auto', 'local_first', 'remote_first', 'compute_first', 'custom'] = 'auto'
    host_preference_order: list[str] = Field(default_factory=list, max_length=100)
    weight_host_preference: float = Field(default=3.0, ge=0.0, le=10.0, allow_inf_nan=False)
    strict_priority_bands: bool = True
    band_promote_after_s: int = Field(default=600, ge=0, le=86400)
    drain_after_s: int = Field(default=10, ge=0, le=3600)
    drain_max_s: int = Field(default=900, ge=0, le=86400)

    @model_validator(mode='after')
    def validate_policy(self):
        order: list[str] = []
        for raw in self.host_preference_order or []:
            node_id = str(raw).strip()[:100]
            if node_id and node_id not in order:
                order.append(node_id)
        self.host_preference_order = order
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
    runtime: Literal['ollama', 'lmstudio', 'comfyui', 'vllm', 'llamacpp', 'mlx', 'dkol']
    model_type: str = Field(default='llm', max_length=30)
    runtime_model: str = Field(min_length=1, max_length=90)
    capability: str = Field(min_length=1, max_length=100)
    description: str = Field(default='', max_length=500)
    size_bytes: int | None = Field(default=None, ge=0)
    mmproj_size_bytes: int | None = Field(default=None, ge=0)
    max_context_length: int | None = Field(default=None, ge=1)
    mtp_supported: bool | None = None


class Heartbeat(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    mode: Literal['demo', 'host']
    capabilities: list[str] = Field(default_factory=list, max_length=1024)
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


class ReservedGpus(BaseModel):
    gpu_indices: list[Annotated[int, Field(ge=0, le=63)]] = Field(default_factory=list, max_length=16)


class RuntimePreference(BaseModel):
    runtime: Literal['lmstudio', 'ollama', 'vllm', 'llamacpp', 'mlx']


class RuntimeSettings(BaseModel):
    default_runtime: Literal['lmstudio', 'ollama', 'vllm', 'llamacpp', 'mlx'] | None = None
    runtime_autostart: bool | None = None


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
    status: Literal['running', 'completed', 'cancelled', 'failed', 'unknown', 'resource_wait'] = 'running'
    message: str | None = Field(default=None, max_length=2000)
    result: dict | None = None
    runtime_state: dict | None = None


class LlamaInstanceRequest(BaseModel):
    """A remote agent's request for GCC's per-GPU llama-server instances on its SSH-connected host."""
    action: Literal['instances', 'instance_load', 'instance_unload']
    job_id: str | None = Field(default=None, max_length=64)
    attempt_id: str | None = Field(default=None, max_length=64)
    model: str | None = Field(default=None, min_length=1, max_length=200)
    gpu_indices: list[int] | None = Field(default=None, max_length=16)
    context_length: int | None = Field(default=None, ge=256, le=1_048_576)
    # A single-GPU replica of the model for a scheduler-assigned request (several cards may each hold one).
    replica: bool = False
    parallel_slots: int | None = Field(default=None, ge=1, le=16)
    kv_cache_quantization: Literal['f16', 'q8_0', 'q4_0'] | None = None
    flash_attention: bool | None = None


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
    # Cloud API reference rates (USD). Naming a preset without rates fills them from it.
    cloud_ref_preset: str = Field(default='openai_mid', max_length=40)
    cloud_ref_input_usd_per_1m: float = Field(default=2.0, ge=0.0, le=10000.0)
    cloud_ref_output_usd_per_1m: float = Field(default=10.0, ge=0.0, le=10000.0)
    cloud_ref_embed_usd_per_1m: float = Field(default=0.02, ge=0.0, le=10000.0)
    cloud_ref_image_usd_each: float = Field(default=0.053, ge=0.0, le=100.0)
    cloud_ref_fx_rate: float | None = Field(default=None, gt=0.0, le=1000000.0)

    @model_validator(mode='after')
    def check_tariff(self):
        self.currency = _normalize_currency_code(self.currency)
        if self.apply_preset is not None and self.apply_preset not in TARIFF_PRESETS:
            raise ValueError(f'Unknown tariff preset: {self.apply_preset}')
        if self.cloud_ref_preset != 'custom' and self.cloud_ref_preset not in CLOUD_REF_PRESETS:
            raise ValueError(f'Unknown cloud reference preset: {self.cloud_ref_preset}')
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
        # normalize_allowed_apis only returns members of AllowedApi
        self.allowed_apis = cast(list[AllowedApi], normalize_allowed_apis(self.allowed_apis))
        self.source_tag = sanitize_source_tag(self.name, self.source_tag, allowed_apis=self.allowed_apis)
        return self


class ResolveJobInput(BaseModel):
    resolution: Literal['failed', 'cancelled'] = 'failed'
    reason: str | None = Field(default=None, max_length=500)


class McpTokenVerify(BaseModel):
    token: str = Field(default='', max_length=4096)


class AgentArtifactUpload(BaseModel):
    node_id: str = Field(min_length=1, max_length=100)
    attempt_id: str = Field(min_length=1, max_length=64)
    filename: str = Field(min_length=1, max_length=255)
    mime_type: str = Field(default='image/png', min_length=1, max_length=100)
    data_base64: str = Field(min_length=1)


class WebAuthLoginInput(BaseModel):
    username: str = Field(default='', max_length=128)
    password: str = Field(default='', max_length=256)


class StorageDelete(BaseModel):
    entry_id: str = Field(min_length=1, max_length=200)
