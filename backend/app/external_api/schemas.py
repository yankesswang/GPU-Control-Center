"""Request models for the OpenAI-compatible and native External APIs."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from ..node_control import ModelAction
from .resolution import SlaClass


class DkolImageRequest(BaseModel):
    model: Literal['dkol:minimax', 'dkol:qwen']
    params: dict[str, Any]
    reference_image: str | None = Field(default=None, max_length=28_000_000)
    name: str = Field(default='Digital KOL 生圖', min_length=1, max_length=120)
    source: str = Field(default='digital_KOL', min_length=1, max_length=80)


class ChatMessage(BaseModel):
    role: str = Field(min_length=1, max_length=32)
    content: str | list[Any] | None = ''
    images: list[str] | None = None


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
    reasoning_effort: str | None = Field(default=None, max_length=32)
    think: bool | None = None
    num_ctx: int | None = Field(default=None, ge=256, le=262144)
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
    timeout_seconds: float | None = Field(default=None, ge=5.0, le=600.0)
    webhook_url: str | None = Field(default=None, max_length=1000)
    webhook_secret: str | None = Field(default=None, max_length=256)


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
    timeout_seconds: float | None = Field(default=None, ge=5.0, le=600.0)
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
