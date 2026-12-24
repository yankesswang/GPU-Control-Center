"""Request models for the OpenAI-compatible and native External APIs."""
from __future__ import annotations

from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, Field, field_validator

from ..node_control import ModelAction
from .resolution import SlaClass


class DkolImageRequest(BaseModel):
    model: Literal['dkol:minimax', 'dkol:qwen']
    params: dict[str, Any]
    reference_image: str | None = Field(default=None, max_length=28_000_000)
    name: str = Field(default='Digital KOL 生圖', min_length=1, max_length=120)
    source: str = Field(default='digital_KOL', min_length=1, max_length=80)
    priority: int = Field(default=0, ge=0, le=10)


class DkolSpeechRequest(BaseModel):
    model: Literal['dkol:breezyvoice'] = 'dkol:breezyvoice'
    input: str = Field(min_length=1, max_length=1600)
    voice: str = Field(default='default', min_length=1, max_length=96)
    speed: float = Field(default=1, ge=0.5, le=2)
    buffered: bool = False
    source: str = Field(default='digital_KOL', min_length=1, max_length=80)
    priority: int = Field(default=5, ge=0, le=10)


class DkolAsrRequest(BaseModel):
    model: Literal['dkol.asr:qwen3-asr-1.7b']
    source_url: str = Field(min_length=1, max_length=2048)
    language: str = Field(default='auto', pattern=r'^(auto|[a-z]{2,3}(-[A-Za-z]{2,4})?)$')
    name: str = Field(default='Digital KOL 轉錄', min_length=1, max_length=120)
    source: str = Field(default='digital_KOL', min_length=1, max_length=80)
    priority: int = Field(default=0, ge=0, le=10)

    @field_validator('source_url')
    @classmethod
    def _http_url(cls, value: str) -> str:
        parsed = urlsplit(value)
        if parsed.scheme not in ('http', 'https') or not parsed.hostname:
            raise ValueError('source_url must be an http or https URL')
        return value


class ChatMessage(BaseModel):
    role: str = Field(min_length=1, max_length=32)
    content: str | list[Any] | None = ''
    images: list[str] | None = None
    name: str | None = Field(default=None, max_length=128)
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = Field(default=None, max_length=128)


class OpenAIChatRequest(BaseModel):
    model: str = Field(default='auto', max_length=120)
    messages: list[ChatMessage] = Field(min_length=1, max_length=200)
    max_tokens: int = Field(default=512, ge=1, le=32768)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=0, le=500)
    min_p: float | None = Field(default=None, ge=0.0, le=1.0)
    repeat_penalty: float | None = Field(default=None, ge=0.5, le=2.5)
    presence_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    frequency_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    seed: int | None = Field(default=None, ge=0, le=2147483647)
    stop: str | list[str] | None = None
    stream: bool = False
    response_format: dict[str, Any] | None = None
    tools: list[dict[str, Any]] | None = Field(default=None, max_length=128)
    tool_choice: str | dict[str, Any] | None = None
    parallel_tool_calls: bool | None = None
    reasoning_effort: str | None = Field(default=None, max_length=32)
    think: bool | None = None
    num_ctx: int | None = Field(default=None, ge=256, le=262144)
    draft_num_predict: int | None = Field(default=None, ge=0, le=32, strict=True)
    context_overflow: Literal['reject', 'truncate'] | None = None
    # Optional GCC extensions in body
    name: str | None = Field(default=None, max_length=120)
    source: str | None = Field(default=None, max_length=80)
    priority: int | None = Field(default=None, ge=0, le=10)
    sla_class: SlaClass | None = None
    deadline_seconds: int | None = Field(default=None, ge=5, le=86400)
    preferred_node_id: str | None = Field(default=None, max_length=100)
    fallback_models: list[str] | None = Field(default=None, max_length=5)
    allow_defer: bool | None = None
    session_id: str | None = Field(default=None, max_length=128)
    timeout_seconds: float | None = Field(default=None, ge=5.0, le=1800.0)
    webhook_url: str | None = Field(default=None, max_length=1000)
    webhook_secret: str | None = Field(default=None, max_length=256)


class OpenAIEmbeddingRequest(BaseModel):
    model: str = Field(default='auto', max_length=120)
    input: str | list[str]
    encoding_format: Literal['float', 'base64'] = 'float'
    dimensions: int | None = Field(default=None, ge=1, le=16384)
    user: str | None = Field(default=None, max_length=128)
    # Optional GCC scheduling extensions
    name: str | None = Field(default=None, max_length=120)
    source: str | None = Field(default=None, max_length=80)
    priority: int | None = Field(default=None, ge=0, le=10)
    sla_class: SlaClass | None = None
    deadline_seconds: int | None = Field(default=None, ge=5, le=86400)
    preferred_node_id: str | None = Field(default=None, max_length=100)
    allow_defer: bool | None = None
    timeout_seconds: float | None = Field(default=None, ge=5.0, le=600.0)


class AnthropicMessageRequest(BaseModel):
    model: str = Field(default='auto', max_length=120)
    max_tokens: int = Field(default=1024, ge=1, le=32768)
    messages: list[dict[str, Any]] = Field(min_length=1, max_length=200)
    system: str | list[dict[str, Any]] | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=0, le=500)
    stop_sequences: list[str] | None = None
    stream: bool = False
    tools: list[dict[str, Any]] | None = Field(default=None, max_length=128)
    tool_choice: dict[str, Any] | None = None
    thinking: dict[str, Any] | None = None
    metadata: dict[str, Any] | None = None
    # Optional GCC scheduling extensions
    name: str | None = Field(default=None, max_length=120)
    source: str | None = Field(default=None, max_length=80)
    priority: int | None = Field(default=None, ge=0, le=10)
    sla_class: SlaClass | None = None
    deadline_seconds: int | None = Field(default=None, ge=5, le=86400)
    preferred_node_id: str | None = Field(default=None, max_length=100)
    fallback_models: list[str] | None = Field(default=None, max_length=5)
    allow_defer: bool | None = None
    session_id: str | None = Field(default=None, max_length=128)
    timeout_seconds: float | None = Field(default=None, ge=5.0, le=600.0)
    context_overflow: Literal['reject', 'truncate'] | None = None


class AnthropicCountTokensRequest(BaseModel):
    model: str = Field(default='auto', max_length=120)
    messages: list[dict[str, Any]] = Field(default_factory=list, max_length=200)
    system: str | list[dict[str, Any]] | None = None
    tools: list[dict[str, Any]] | None = None


class OpenAIImageRequest(BaseModel):
    prompt: str | None = Field(default=None, max_length=16000)
    model: str = Field(default='comfyui:auto', max_length=120)
    n: int = Field(default=1, ge=1, le=4)
    size: str = Field(default='1024x1024', max_length=32)
    response_format: Literal['b64_json', 'url'] = 'b64_json'
    # ComfyUI extensions
    negative_prompt: str | None = Field(default=None, max_length=16000)
    steps: int = Field(default=20, ge=1, le=100)
    cfg: float = Field(default=7.0, ge=1.0, le=20.0)
    seed: int | None = None
    sampler_name: str | None = Field(default=None, max_length=64)
    scheduler: str | None = Field(default=None, max_length=64)
    denoise: float | None = Field(default=None, ge=0.05, le=1.0)
    input_image: str | None = None
    lora_name: str | None = Field(default=None, max_length=200)
    lora_strength: float | None = Field(default=None, ge=-2.0, le=3.0)
    lora_strength_model: float | None = Field(default=None, ge=-2.0, le=3.0)
    lora_strength_clip: float | None = Field(default=None, ge=-2.0, le=3.0)
    gpu_index: int | None = Field(default=None, ge=0, le=32)
    workflow: dict[str, Any] | None = None
    overrides: dict[str, Any] | None = None
    input_images: dict[str, str] | None = None
    # GCC scheduling extensions
    name: str | None = Field(default=None, max_length=120)
    source: str | None = Field(default=None, max_length=80)
    priority: int | None = Field(default=None, ge=0, le=10)
    sla_class: SlaClass | None = None
    deadline_seconds: int | None = Field(default=None, ge=5, le=86400)
    preferred_node_id: str | None = Field(default=None, max_length=100)
    allow_defer: bool | None = None
    timeout_seconds: float | None = Field(default=None, ge=10.0, le=600.0)
    webhook_url: str | None = Field(default=None, max_length=1000)
    webhook_secret: str | None = Field(default=None, max_length=256)


class NativeTextGenerateRequest(BaseModel):
    prompt: str | None = Field(default=None, max_length=32000)
    system_prompt: str | None = Field(default=None, max_length=16000)
    messages: list[ChatMessage] | None = Field(default=None, max_length=200)
    model: str = Field(default='auto', max_length=120)
    max_tokens: int = Field(default=512, ge=1, le=32768)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=0, le=500)
    min_p: float | None = Field(default=None, ge=0.0, le=1.0)
    repeat_penalty: float | None = Field(default=None, ge=0.5, le=2.5)
    presence_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    frequency_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    seed: int | None = Field(default=None, ge=0, le=2147483647)
    stop: str | list[str] | None = None
    response_format: dict[str, Any] | None = None
    reasoning_effort: str | None = Field(default=None, max_length=32)
    think: bool | None = None
    num_ctx: int | None = Field(default=None, ge=256, le=262144)
    draft_num_predict: int | None = Field(default=None, ge=0, le=32, strict=True)
    context_overflow: Literal['reject', 'truncate'] | None = None
    name: str | None = Field(default=None, max_length=120)
    source: str | None = Field(default=None, max_length=80)
    priority: int = Field(default=0, ge=0, le=10)
    sla_class: SlaClass | None = None
    deadline_seconds: int | None = Field(default=None, ge=5, le=86400)
    preferred_node_id: str | None = Field(default=None, max_length=100)
    fallback_models: list[str] | None = Field(default=None, max_length=5)
    allow_defer: bool | None = None
    session_id: str | None = Field(default=None, max_length=128)
    wait: bool = True
    timeout_seconds: float = Field(default=180.0, ge=5.0, le=600.0)
    webhook_url: str | None = Field(default=None, max_length=1000)
    webhook_secret: str | None = Field(default=None, max_length=256)


class NativeImageGenerateRequest(BaseModel):
    prompt: str | None = Field(default=None, max_length=16000)
    negative_prompt: str | None = Field(default=None, max_length=16000)
    model: str | None = Field(default=None, max_length=120)
    width: int = Field(default=1024, ge=256, le=2048)
    height: int = Field(default=1024, ge=256, le=2048)
    steps: int = Field(default=20, ge=1, le=100)
    cfg: float = Field(default=7.0, ge=1.0, le=20.0)
    seed: int | None = None
    sampler_name: str | None = Field(default=None, max_length=64)
    scheduler: str | None = Field(default=None, max_length=64)
    batch_size: int = Field(default=1, ge=1, le=4)
    input_image: str | None = None
    denoise: float | None = Field(default=None, ge=0.05, le=1.0)
    lora_name: str | None = Field(default=None, max_length=200)
    lora_strength: float | None = Field(default=None, ge=-2.0, le=3.0)
    lora_strength_model: float | None = Field(default=None, ge=-2.0, le=3.0)
    lora_strength_clip: float | None = Field(default=None, ge=-2.0, le=3.0)
    gpu_index: int | None = Field(default=None, ge=0, le=32)
    workflow: dict[str, Any] | None = None
    overrides: dict[str, Any] | None = None
    input_images: dict[str, str] | None = None
    include_b64: bool = False
    wait: bool = True
    timeout_seconds: float = Field(default=300.0, ge=10.0, le=600.0)
    name: str | None = Field(default=None, max_length=120)
    source: str | None = Field(default=None, max_length=80)
    priority: int = Field(default=0, ge=0, le=10)
    sla_class: SlaClass | None = None
    deadline_seconds: int | None = Field(default=None, ge=5, le=86400)
    preferred_node_id: str | None = Field(default=None, max_length=100)
    allow_defer: bool | None = None
    webhook_url: str | None = Field(default=None, max_length=1000)
    webhook_secret: str | None = Field(default=None, max_length=256)


class UnifiedJobSubmitRequest(BaseModel):
    task_type: Literal['text_generate', 'image_generate', 'comfy_workflow'] = 'text_generate'
    name: str | None = Field(default=None, max_length=120)
    source: str | None = Field(default=None, max_length=80)
    model: str | None = Field(default=None, max_length=120)
    priority: int = Field(default=0, ge=0, le=10)
    sla_class: SlaClass | None = None
    deadline_seconds: int | None = Field(default=None, ge=5, le=86400)
    preferred_node_id: str | None = Field(default=None, max_length=100)
    fallback_models: list[str] | None = Field(default=None, max_length=5)
    allow_defer: bool | None = None
    session_id: str | None = Field(default=None, max_length=128)
    timeout_seconds: float | None = Field(default=None, ge=5.0, le=3600.0)  # comfy_workflow video jobs; text/image runners clamp their own
    webhook_url: str | None = Field(default=None, max_length=1000)
    webhook_secret: str | None = Field(default=None, max_length=256)
    # Text params
    prompt: str | None = Field(default=None, max_length=32000)
    system_prompt: str | None = Field(default=None, max_length=16000)
    messages: list[ChatMessage] | None = Field(default=None, max_length=200)
    max_tokens: int = Field(default=512, ge=1, le=32768)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=0, le=500)
    min_p: float | None = Field(default=None, ge=0.0, le=1.0)
    repeat_penalty: float | None = Field(default=None, ge=0.5, le=2.5)
    presence_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    frequency_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    stop: str | list[str] | None = None
    response_format: dict[str, Any] | None = None
    reasoning_effort: str | None = Field(default=None, max_length=32)
    think: bool | None = None
    num_ctx: int | None = Field(default=None, ge=256, le=262144)
    draft_num_predict: int | None = Field(default=None, ge=0, le=32, strict=True)
    context_overflow: Literal['reject', 'truncate'] | None = None
    # Image / ComfyUI params
    negative_prompt: str | None = Field(default=None, max_length=16000)
    width: int = Field(default=1024, ge=256, le=2048)
    height: int = Field(default=1024, ge=256, le=2048)
    steps: int = Field(default=20, ge=1, le=100)
    cfg: float = Field(default=7.0, ge=1.0, le=20.0)
    seed: int | None = None
    sampler_name: str | None = Field(default=None, max_length=64)
    scheduler: str | None = Field(default=None, max_length=64)
    batch_size: int = Field(default=1, ge=1, le=4)
    input_image: str | None = None
    denoise: float | None = Field(default=None, ge=0.05, le=1.0)
    lora_name: str | None = Field(default=None, max_length=200)
    lora_strength: float | None = Field(default=None, ge=-2.0, le=3.0)
    lora_strength_model: float | None = Field(default=None, ge=-2.0, le=3.0)
    lora_strength_clip: float | None = Field(default=None, ge=-2.0, le=3.0)
    gpu_index: int | None = Field(default=None, ge=0, le=32)
    workflow: dict[str, Any] | None = None
    overrides: dict[str, Any] | None = None
    input_images: dict[str, str] | None = None


class ExternalModelAction(ModelAction):
    host_password: str | None = Field(default=None, max_length=128)


class ExternalResolveJob(BaseModel):
    resolution: Literal['failed', 'cancelled'] = 'failed'
    reason: str | None = Field(default=None, max_length=500)
    host_password: str | None = Field(default=None, max_length=128)
