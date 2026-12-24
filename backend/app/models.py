from datetime import datetime, timezone
from uuid import uuid4
from sqlalchemy import BigInteger, Boolean, DateTime, Float, ForeignKey, Index, Integer, JSON, String, Text, text
from sqlalchemy.orm import Mapped, mapped_column
from .db import Base


def now():
    return datetime.now(timezone.utc)


class Node(Base):
    __tablename__ = 'nodes'
    id: Mapped[str] = mapped_column(String(100), primary_key=True)
    name: Mapped[str] = mapped_column(String(100))
    name_customized: Mapped[bool] = mapped_column(Boolean, default=False, server_default='false')
    mode: Mapped[str] = mapped_column(String(20))
    connection_host: Mapped[str | None] = mapped_column(String(500), nullable=True, unique=True)
    connection_services: Mapped[dict] = mapped_column(JSON, default=dict, server_default='{}')
    ssh_username: Mapped[str | None] = mapped_column(String(128), nullable=True)
    ssh_port: Mapped[int] = mapped_column(Integer, default=22, server_default='22')
    ssh_auto_connect: Mapped[bool] = mapped_column(Boolean, default=False, server_default='false')
    auth_password_hash: Mapped[str | None] = mapped_column(String(256), nullable=True)
    auth_version: Mapped[int] = mapped_column(Integer, default=0, server_default='0')
    default_runtime: Mapped[str] = mapped_column(String(20), default='lmstudio', server_default='lmstudio')
    runtime_autostart: Mapped[bool] = mapped_column(Boolean, default=True, server_default='true')
    model_aliases: Mapped[dict] = mapped_column(JSON, default=dict, server_default='{}')
    model_notes: Mapped[dict] = mapped_column(JSON, default=dict, server_default='{}')
    hidden_models: Mapped[list] = mapped_column(JSON, default=list, server_default='[]')
    maintenance: Mapped[bool] = mapped_column(Boolean, default=False)
    # GPU indices the user keeps for personal use: the scheduler places no job on them while listed.
    reserved_gpus: Mapped[list] = mapped_column(JSON, default=list, server_default='[]')
    capabilities: Mapped[list] = mapped_column(JSON, default=list)
    model_catalog: Mapped[list] = mapped_column(JSON, default=list)
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)
    last_seen: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class Job(Base):
    __tablename__ = 'jobs'
    __table_args__ = (
        Index(
            'uq_jobs_source_idempotency',
            'source',
            'idempotency_key',
            unique=True,
            postgresql_where=text('idempotency_key IS NOT NULL'),
            sqlite_where=text('idempotency_key IS NOT NULL'),
        ),
        Index('ix_jobs_node_status_gpu', 'node_id', 'status', 'assigned_gpu_index'),
        Index('ix_jobs_status_finished_at', 'status', 'finished_at'),
        Index('ix_jobs_status_lease_until', 'status', 'lease_until'),
        Index('ix_jobs_created_at', 'created_at'),
    )
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    name: Mapped[str] = mapped_column(String(120))
    source: Mapped[str] = mapped_column(String(80))
    idempotency_key: Mapped[str | None] = mapped_column(String(128), nullable=True)
    model: Mapped[str] = mapped_column(String(100), default='demo.progress')
    priority: Mapped[int] = mapped_column(Integer, default=0)
    steps: Mapped[int] = mapped_column(Integer, default=20)
    parameters: Mapped[dict] = mapped_column(JSON, default=dict)
    runtime_state: Mapped[dict] = mapped_column(JSON, default=dict)
    status: Mapped[str] = mapped_column(String(20), default='queued', index=True)
    cancel_requested: Mapped[bool] = mapped_column(Boolean, default=False)
    progress: Mapped[float] = mapped_column(Float, default=0)
    node_id: Mapped[str | None] = mapped_column(ForeignKey('nodes.id'), nullable=True)
    assigned_gpu_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    attempt_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    lease_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    result: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class Event(Base):
    __tablename__ = 'events'
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    job_id: Mapped[str] = mapped_column(ForeignKey('jobs.id', ondelete='CASCADE'), index=True)
    message: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class PowerSample(Base):
    __tablename__ = 'power_samples'
    __table_args__ = (
        Index('ix_power_samples_node_recorded', 'node_id', 'recorded_at'),
    )
    id: Mapped[int] = mapped_column(BigInteger().with_variant(Integer, 'sqlite'), primary_key=True, autoincrement=True)
    node_id: Mapped[str] = mapped_column(String(100), index=True)
    node_name: Mapped[str] = mapped_column(String(100))
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, index=True)
    interval_s: Mapped[float] = mapped_column(Float, default=4.0)
    gpu_power_w: Mapped[float] = mapped_column(Float, default=0.0)
    gpu_count: Mapped[int] = mapped_column(Integer, default=0)
    avg_utilization: Mapped[float | None] = mapped_column(Float, nullable=True)
    avg_temperature_c: Mapped[float | None] = mapped_column(Float, nullable=True)
    per_gpu: Mapped[list] = mapped_column(JSON, default=list, server_default='[]')
    active_job_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    active_model: Mapped[str | None] = mapped_column(String(100), nullable=True)
    simulated: Mapped[bool] = mapped_column(Boolean, default=False, server_default='false')


DEFAULT_TOU_SCHEDULE = {
    'weekday': [
        {'start': 16, 'end': 22, 'tier': 'peak'},
        {'start': 9, 'end': 16, 'tier': 'mid_peak'},
        {'start': 22, 'end': 24, 'tier': 'mid_peak'},
    ],
    'saturday': [
        {'start': 9, 'end': 24, 'tier': 'mid_peak'},
    ],
    'sunday': [],
}

DEFAULT_TIERED_RATES = [
    {'up_to_kwh': 120, 'rate': 1.68, 'non_summer_rate': 1.68},
    {'up_to_kwh': 330, 'rate': 2.45, 'non_summer_rate': 2.16},
    {'up_to_kwh': 500, 'rate': 3.70, 'non_summer_rate': 3.03},
    {'up_to_kwh': 700, 'rate': 5.04, 'non_summer_rate': 4.14},
    {'up_to_kwh': 1000, 'rate': 6.24, 'non_summer_rate': 5.07},
    {'up_to_kwh': None, 'rate': 8.46, 'non_summer_rate': 6.63},
]


class TariffSetting(Base):
    __tablename__ = 'tariff_settings'
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default='default')
    currency: Mapped[str] = mapped_column(String(8), default='TWD', server_default='TWD')
    tariff_mode: Mapped[str] = mapped_column(String(20), default='tou_tw', server_default='tou_tw')
    use_seasonal_rates: Mapped[bool] = mapped_column(Boolean, default=True, server_default='true')
    flat_rate: Mapped[float] = mapped_column(Float, default=3.85)
    peak_rate: Mapped[float] = mapped_column(Float, default=5.06)
    mid_peak_rate: Mapped[float] = mapped_column(Float, default=4.46, server_default='4.46')
    off_peak_rate: Mapped[float] = mapped_column(Float, default=2.06)
    non_summer_peak_rate: Mapped[float] = mapped_column(Float, default=4.86)
    non_summer_mid_peak_rate: Mapped[float] = mapped_column(Float, default=4.06, server_default='4.06')
    non_summer_off_peak_rate: Mapped[float] = mapped_column(Float, default=1.99)
    peak_start_hour: Mapped[int] = mapped_column(Integer, default=9)
    peak_end_hour: Mapped[int] = mapped_column(Integer, default=24)
    weekend_off_peak: Mapped[bool] = mapped_column(Boolean, default=True, server_default='true')
    tou_schedule: Mapped[dict] = mapped_column(
        JSON,
        default=lambda: {k: [dict(w) for w in v] for k, v in DEFAULT_TOU_SCHEDULE.items()},
        server_default='{"weekday": [{"start": 16, "end": 22, "tier": "peak"}, {"start": 9, "end": 16, "tier": "mid_peak"}, {"start": 22, "end": 24, "tier": "mid_peak"}], "saturday": [{"start": 9, "end": 24, "tier": "mid_peak"}], "sunday": []}',
    )
    non_summer_tou_schedule: Mapped[dict | None] = mapped_column(JSON, nullable=True, default=None)
    billing_cycle_months: Mapped[int] = mapped_column(Integer, default=1, server_default='1')
    tiered_baseline_kwh: Mapped[float] = mapped_column(Float, default=0.0, server_default='0.0')
    tiered_rates: Mapped[list] = mapped_column(
        JSON,
        default=lambda: [dict(r) for r in DEFAULT_TIERED_RATES],
        server_default='[{"up_to_kwh": 120, "rate": 1.68, "non_summer_rate": 1.68}, {"up_to_kwh": 330, "rate": 2.45, "non_summer_rate": 2.16}, {"up_to_kwh": 500, "rate": 3.7, "non_summer_rate": 3.03}, {"up_to_kwh": 700, "rate": 5.04, "non_summer_rate": 4.14}, {"up_to_kwh": 1000, "rate": 6.24, "non_summer_rate": 5.07}, {"up_to_kwh": null, "rate": 8.46, "non_summer_rate": 6.63}]',
    )
    fixed_monthly_charge: Mapped[float] = mapped_column(Float, default=0.0, server_default='0.0')
    tax_rate_pct: Mapped[float] = mapped_column(Float, default=0.0, server_default='0.0')
    summer_months: Mapped[list] = mapped_column(JSON, default=lambda: [6, 7, 8, 9], server_default='[6, 7, 8, 9]')
    timezone_offset_hours: Mapped[float] = mapped_column(Float, default=8.0)
    pue_factor: Mapped[float] = mapped_column(Float, default=1.12)
    base_host_watts: Mapped[float] = mapped_column(Float, default=85.0)
    co2_kg_per_kwh: Mapped[float] = mapped_column(Float, default=0.494)
    monthly_budget: Mapped[float | None] = mapped_column(Float, nullable=True, default=3000.0)
    # Cloud API reference rates (USD) for the savings estimate; defaults are the openai_mid preset.
    cloud_ref_preset: Mapped[str] = mapped_column(String(40), default='openai_mid', server_default='openai_mid')
    cloud_ref_input_usd_per_1m: Mapped[float] = mapped_column(Float, default=2.0, server_default='2.0')
    cloud_ref_output_usd_per_1m: Mapped[float] = mapped_column(Float, default=10.0, server_default='10.0')
    cloud_ref_embed_usd_per_1m: Mapped[float] = mapped_column(Float, default=0.02, server_default='0.02')
    cloud_ref_image_usd_each: Mapped[float] = mapped_column(Float, default=0.053, server_default='0.053')
    # Local currency per USD; null means the built-in rate for the tariff currency.
    cloud_ref_fx_rate: Mapped[float | None] = mapped_column(Float, nullable=True, default=None)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class ElectricityBill(Base):
    __tablename__ = 'electricity_bills'
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    billing_date: Mapped[str] = mapped_column(String(10), index=True)
    period_start: Mapped[str] = mapped_column(String(10))
    period_end: Mapped[str] = mapped_column(String(10))
    label: Mapped[str] = mapped_column(String(120))
    category: Mapped[str] = mapped_column(String(32), default='utility_bill', server_default='utility_bill')
    node_id: Mapped[str | None] = mapped_column(String(100), nullable=True)
    kwh: Mapped[float] = mapped_column(Float)
    cost: Mapped[float] = mapped_column(Float)
    currency: Mapped[str] = mapped_column(String(8), default='TWD', server_default='TWD')
    peak_kwh: Mapped[float | None] = mapped_column(Float, nullable=True)
    off_peak_kwh: Mapped[float | None] = mapped_column(Float, nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class McpToken(Base):
    __tablename__ = 'mcp_tokens'
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    name: Mapped[str] = mapped_column(String(100))
    source_tag: Mapped[str] = mapped_column(String(80))
    role: Mapped[str] = mapped_column(String(20), default='infer', server_default='infer')
    allowed_apis: Mapped[list] = mapped_column(JSON, default=lambda: ['mcp', 'api'], server_default='["mcp", "api"]')
    token_prefix: Mapped[str] = mapped_column(String(24))
    token_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    request_count: Mapped[int] = mapped_column(BigInteger, default=0, server_default='0')
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class HardwareSample(Base):
    __tablename__ = 'hardware_samples'
    __table_args__ = (
        Index('ix_hardware_samples_node_recorded', 'node_id', 'recorded_at'),
    )
    id: Mapped[int] = mapped_column(BigInteger().with_variant(Integer, 'sqlite'), primary_key=True, autoincrement=True)
    node_id: Mapped[str] = mapped_column(String(100), index=True)
    node_name: Mapped[str] = mapped_column(String(100))
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, index=True)
    interval_s: Mapped[float] = mapped_column(Float, default=4.0)
    cpu_percent: Mapped[float | None] = mapped_column(Float, nullable=True)
    cpu_temp_c: Mapped[float | None] = mapped_column(Float, nullable=True)
    load_avg_1m: Mapped[float | None] = mapped_column(Float, nullable=True)
    ram_percent: Mapped[float | None] = mapped_column(Float, nullable=True)
    ram_used_gb: Mapped[float | None] = mapped_column(Float, nullable=True)
    ram_total_gb: Mapped[float | None] = mapped_column(Float, nullable=True)
    disk_percent: Mapped[float | None] = mapped_column(Float, nullable=True)
    disk_free_gb: Mapped[float | None] = mapped_column(Float, nullable=True)
    disk_total_gb: Mapped[float | None] = mapped_column(Float, nullable=True)
    gpu_count: Mapped[int] = mapped_column(Integer, default=0)
    avg_gpu_util: Mapped[float | None] = mapped_column(Float, nullable=True)
    max_gpu_util: Mapped[float | None] = mapped_column(Float, nullable=True)
    total_vram_used_mb: Mapped[float | None] = mapped_column(Float, nullable=True)
    total_vram_total_mb: Mapped[float | None] = mapped_column(Float, nullable=True)
    avg_gpu_temp_c: Mapped[float | None] = mapped_column(Float, nullable=True)
    max_gpu_temp_c: Mapped[float | None] = mapped_column(Float, nullable=True)
    total_power_w: Mapped[float | None] = mapped_column(Float, nullable=True)
    sensor_temps: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    per_gpu: Mapped[list] = mapped_column(JSON, default=list, server_default='[]')
    runtimes_online: Mapped[dict] = mapped_column(JSON, default=dict, server_default='{}')
    active_job_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    active_model: Mapped[str | None] = mapped_column(String(100), nullable=True)
    simulated: Mapped[bool] = mapped_column(Boolean, default=False, server_default='false')


class HardwareEvent(Base):
    __tablename__ = 'hardware_events'
    __table_args__ = (
        Index('ix_hardware_events_node_recorded', 'node_id', 'recorded_at'),
    )
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, index=True)
    node_id: Mapped[str] = mapped_column(String(100), index=True)
    node_name: Mapped[str] = mapped_column(String(100))
    gpu_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    severity: Mapped[str] = mapped_column(String(16), default='info', server_default='info')
    event_type: Mapped[str] = mapped_column(String(40), index=True)
    metric_name: Mapped[str | None] = mapped_column(String(40), nullable=True)
    metric_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    threshold: Mapped[float | None] = mapped_column(Float, nullable=True)
    message: Mapped[str] = mapped_column(Text)
    acknowledged: Mapped[bool] = mapped_column(Boolean, default=False, server_default='false')
    simulated: Mapped[bool] = mapped_column(Boolean, default=False, server_default='false')


class SchedulerPolicy(Base):
    __tablename__ = 'scheduler_policies'
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default='default')
    mode: Mapped[str] = mapped_column(String(32), default='balanced', server_default='balanced')
    weight_priority: Mapped[float] = mapped_column(Float, default=1.0, server_default='1.0')
    weight_aging: Mapped[float] = mapped_column(Float, default=1.0, server_default='1.0')
    weight_deadline: Mapped[float] = mapped_column(Float, default=2.5, server_default='2.5')
    weight_fairness: Mapped[float] = mapped_column(Float, default=2.2, server_default='2.2')
    weight_warm_affinity: Mapped[float] = mapped_column(Float, default=2.8, server_default='2.8')
    weight_cache_affinity: Mapped[float] = mapped_column(Float, default=1.6, server_default='1.6')
    weight_compute: Mapped[float] = mapped_column(Float, default=1.8, server_default='1.8')
    weight_idle: Mapped[float] = mapped_column(Float, default=2.2, server_default='2.2')
    weight_node_health: Mapped[float] = mapped_column(Float, default=1.8, server_default='1.8')
    weight_sjf: Mapped[float] = mapped_column(Float, default=0.8, server_default='0.8')
    aging_interval_s: Mapped[float] = mapped_column(Float, default=30.0, server_default='30.0')
    fairness_window_s: Mapped[int] = mapped_column(Integer, default=300, server_default='300')
    max_queued_per_source: Mapped[int] = mapped_column(Integer, default=0, server_default='0')
    source_weights: Mapped[dict] = mapped_column(JSON, default=dict, server_default='{}')
    thermal_soft_c: Mapped[float] = mapped_column(Float, default=80.0, server_default='80.0')
    thermal_hard_c: Mapped[float] = mapped_column(Float, default=88.0, server_default='88.0')
    vram_guard_pct: Mapped[float] = mapped_column(Float, default=94.0, server_default='94.0')
    ram_guard_pct: Mapped[float] = mapped_column(Float, default=92.0, server_default='92.0')
    ram_min_available_gb: Mapped[float] = mapped_column(Float, default=4.0, server_default='4.0')
    memory_psi_guard_pct: Mapped[float] = mapped_column(Float, default=20.0, server_default='20.0')
    disk_guard_pct: Mapped[float] = mapped_column(Float, default=95.0, server_default='95.0')
    disk_min_free_gb: Mapped[float] = mapped_column(Float, default=10.0, server_default='10.0')
    protect_display_gpu: Mapped[bool] = mapped_column(Boolean, default=True, server_default='true')
    auto_resource_recovery: Mapped[bool] = mapped_column(Boolean, default=True, server_default='true')
    idle_cache_release_s: Mapped[int] = mapped_column(Integer, default=300, server_default='300')
    recovery_idle_s: Mapped[int] = mapped_column(Integer, default=30, server_default='30')
    recovery_cooldown_s: Mapped[int] = mapped_column(Integer, default=60, server_default='60')
    comfyui_busy_penalty: Mapped[float] = mapped_column(Float, default=2.0, server_default='2.0')
    defer_batch_on_peak_tariff: Mapped[bool] = mapped_column(Boolean, default=False, server_default='false')
    route_reservation_s: Mapped[int] = mapped_column(Integer, default=8, server_default='8')
    routing_margin: Mapped[float] = mapped_column(Float, default=1.0, server_default='1.0')
    circuit_breaker_threshold: Mapped[int] = mapped_column(Integer, default=3, server_default='3')
    circuit_breaker_cooldown_s: Mapped[int] = mapped_column(Integer, default=60, server_default='60')
    host_preference: Mapped[str] = mapped_column(String(32), default='auto', server_default='auto')
    host_preference_order: Mapped[list] = mapped_column(JSON, default=list, server_default='[]')
    weight_host_preference: Mapped[float] = mapped_column(Float, default=3.0, server_default='3.0')
    strict_priority_bands: Mapped[bool] = mapped_column(Boolean, default=True, server_default='true')
    band_promote_after_s: Mapped[int] = mapped_column(Integer, default=600, server_default='600')
    drain_after_s: Mapped[int] = mapped_column(Integer, default=10, server_default='10')
    drain_max_s: Mapped[int] = mapped_column(Integer, default=900, server_default='900')
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class SchedulerDecision(Base):
    __tablename__ = 'scheduler_decisions'
    __table_args__ = (
        Index('ix_scheduler_decisions_recorded', 'recorded_at'),
        Index('ix_scheduler_decisions_source_recorded', 'source', 'recorded_at'),
    )
    id: Mapped[int] = mapped_column(BigInteger().with_variant(Integer, 'sqlite'), primary_key=True, autoincrement=True)
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    action: Mapped[str] = mapped_column(String(32), index=True)
    job_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    job_name: Mapped[str | None] = mapped_column(String(120), nullable=True)
    source: Mapped[str | None] = mapped_column(String(80), nullable=True, index=True)
    model: Mapped[str | None] = mapped_column(String(100), nullable=True)
    sla_class: Mapped[str | None] = mapped_column(String(20), nullable=True)
    selected_node_id: Mapped[str | None] = mapped_column(String(100), nullable=True, index=True)
    selected_node_name: Mapped[str | None] = mapped_column(String(100), nullable=True)
    score: Mapped[float | None] = mapped_column(Float, nullable=True)
    policy_mode: Mapped[str] = mapped_column(String(32), default='balanced', server_default='balanced')
    reason: Mapped[str] = mapped_column(Text)
    breakdown: Mapped[dict] = mapped_column(JSON, default=dict, server_default='{}')


class JobArtifact(Base):
    __tablename__ = 'job_artifacts'
    __table_args__ = (
        Index('ix_job_artifacts_job_id', 'job_id'),
    )
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    job_id: Mapped[str] = mapped_column(String(36), ForeignKey('jobs.id', ondelete='CASCADE'), nullable=False)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    mime_type: Mapped[str] = mapped_column(String(100), nullable=False)
    size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    width: Mapped[int | None] = mapped_column(Integer, nullable=True)
    height: Mapped[int | None] = mapped_column(Integer, nullable=True)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    storage_path: Mapped[str] = mapped_column(String(500), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, nullable=False)


class ModelVramRecord(Base):
    """The latest measured VRAM a model used on a host, kept after it unloads.

    method 'runtime': the runtime reported the model's own memory (per-model telemetry).
    method 'delta': the host's total GPU memory after the load minus before it.
    """
    __tablename__ = 'model_vram_records'
    node_id: Mapped[str] = mapped_column(ForeignKey('nodes.id', ondelete='CASCADE'), primary_key=True)
    model_id: Mapped[str] = mapped_column(String(300), primary_key=True)
    measured_mb: Mapped[float] = mapped_column(Float)
    method: Mapped[str] = mapped_column(String(16))
    job_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    measured_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class ModelVramBaseline(Base):
    """Host GPU memory in use when a load job was claimed; consumed once the load is measured."""
    __tablename__ = 'model_vram_baselines'
    job_id: Mapped[str] = mapped_column(ForeignKey('jobs.id', ondelete='CASCADE'), primary_key=True)
    node_id: Mapped[str] = mapped_column(String(100), index=True)
    model_id: Mapped[str] = mapped_column(String(300))
    baseline_mb: Mapped[float] = mapped_column(Float)
    baseline_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    captured_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
