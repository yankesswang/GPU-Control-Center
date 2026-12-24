# External API Integration Guide

**English** | [繁體中文](external-api.md)

GPU Control Center exposes a standard **OpenAI-compatible API (`/v1/*`)** alongside a **Native REST API (`/api/v1/*`)**, enabling external applications — interactive chatbots, AI content pipelines, internal assistants, batch creative workflows, and background workers — to share your local GPU cluster for **text inference (Ollama / LM Studio)**, **multimodal vision**, and **ComfyUI image generation (including custom workflows)** over HTTP.

---

## MTP acceleration

- **Ollama** supports `draft_num_predict` in the job form, OpenAI-compatible Chat Completions, native text and unified job APIs, and the MCP `chat`, `run_inference`, and `submit_job` tools. Start with `1` on a compatible model and runtime. Use `0` to disable drafting or omit the field to use the model default. Ollama selects the draft mechanism from its model configuration. [Ollama API options](https://github.com/ollama/ollama/blob/main/api/types.go)
- **Native LM Studio** accepts MTP Draft Tokens in the GPU Control Center load dialog, or `load_config.mtp_draft_tokens` in the model load API and the MCP `manage_model` tool. Use a compatible model and engine with a local SDK connection. If LM Studio exposes an Engine Protocol switch, enable it before loading. Use `0` to disable MTP or leave it blank to use defaults. If a required model or runtime is missing, the console asks before opening LM Studio’s official download resources. [LM Studio MTP release notes](https://lmstudio.ai/changelog/lmstudio/lmstudio-v0.4.14)
- **Managed llama-server** uses the host agent setting `LLAMA_DIRECT_MTP_TOKENS` when the GGUF has embedded MTP layers and the binary supports the MTP flags. Set it in the agent environment, restart the agent, and load the model. The load dialog can override this value for an individual model instance. [llama.cpp speculative decoding](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md)
- **External runtimes** configure MTP at startup. Use `--spec-type draft-mtp --spec-draft-n-max 1` for llama-server or `--speculative-config '{"method":"mtp","num_speculative_tokens":1}'` for vLLM with a compatible model. [llama-server options](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) · [vLLM MTP](https://docs.vllm.ai/en/latest/features/speculative_decoding/mtp/)

## 1. Architecture & Central Scheduling Guarantees

Every request from the External API, MCP agents, and the Web Console enters the **same FastAPI + PostgreSQL central job queue and dynamic scheduler** — never parallel queues fighting over the same GPU:

- **Single Queue & Lease (1 Slot per Host)**: Each compute host is leased one managed slot at a time via its native Host Agent (or LAN remote supervisor). The dynamic scheduler ranks queued jobs by SLA tier, priority, wait aging, Fair-Share app weights, warm-model affinity, thermal health, and peak-tariff deferral rules.
- **Full Observability**: Every text or ComfyUI image job submitted via HTTP appears live in the Web Console's Jobs view, complete with generated image previews, event timeline, and scheduler score breakdown.
- **Drop-In SDK Compatibility**: Any app already using the official OpenAI SDK (Python, Node.js/TypeScript, Go, etc.) only needs to swap `base_url` and `api_key`.

---

## 2. Authentication, RBAC & Protocol Scopes

Issue a dedicated token per external application in the Web Console under **Hosts & Access → API & MCP Hub** (for example, one token for `chatbot` and another for `creative-pipeline`):

- **Headers** (either format is accepted):
  - `Authorization: Bearer <token>` (default for OpenAI SDKs)
  - `X-API-Key: <token>`
- **Storage Security**: The plaintext key is shown **once** at creation time; PostgreSQL stores only its **SHA-256 hash**.
- **Protocol Scopes (`allowed_apis`)**:
  - `['mcp', 'api']` (default, prefix `gcc_mcp_`): Grants access to both External API (`/v1`, `/api/v1`) and MCP (`/mcp`).
  - `['api']` (prefix `gcc_api_`): **Recommended for application backends and pipelines** — restricts access strictly to `/v1/*` and `/api/v1/*`.
  - `['mcp']` (prefix `gcc_mcp_`): Restricts access to MCP agents only.
- **Locked Source Attribution & Fair-Share Enforcement**:
  - When authenticated with a token, the central API automatically binds every submitted job's `source` to the token's `source_tag` (e.g., `api:content-pipeline`, `api:chatbot`). Clients cannot spoof their source, keeping Fair-Share scheduling weights and usage auditing accurate.

### Role-Based Access Control (RBAC)

| Role | Permitted Operations | Recommended Use |
| --- | --- | --- |
| `read` | List models/nodes/jobs, stream SSE job progress, download generated image artifacts, inspect scheduler state | Dashboards, monitoring, read-only status consumers |
| `infer` | Everything in `read` + chat/text generation, ComfyUI image generation/workflows, submit/cancel/retry jobs | **Application backends, chatbots, content pipelines (recommended)** |
| `admin` | Everything in `infer` + remote model load/unload (`/api/v1/nodes/{node_id}/model-actions`) | Automation and ops tooling |

> **Local Dev Convenience vs. Auto-Enforcement**: When no active tokens exist and neither `MCP_API_KEY` nor `MCP_REQUIRE_AUTH=true` is set, local requests work without credentials for quick testing. As soon as you issue your first token, authentication is automatically enforced across `/v1/*`, `/api/v1/*`, and `/mcp`.

---

## 3. OpenAI-Compatible API (`/v1/*`)

### 3.1 List Available Models — `GET /v1/models`

Returns all discovered text and image models across the cluster (`ollama:*`, `lmstudio:*`, `comfyui:*`) plus automatic routing aliases (`auto`, `comfyui:auto`).

### 3.2 Chat Completions, Streaming & Vision — `POST /v1/chat/completions`

- **Automatic Model Routing**: Passing `"model": "auto"` lets the scheduler pick an available, warm-cached text model on an online host; or specify an explicit model ID such as `"ollama:qwen3:8b"` or `"lmstudio:..."`.
- **Synchronous & SSE Streaming**:
  - `stream: false` (default): Waits for inference to finish and returns a standard OpenAI `chat.completion` object.
  - `stream: true`: Streams standard `text/event-stream` (`chat.completion.chunk`) deltas for responsive chat UIs.
- **Multimodal Vision**: Pass `{ "type": "image_url", "image_url": { "url": "data:image/jpeg;base64,..." } }` inside `messages[].content` (for security, supply Base64 data URLs rather than arbitrary remote HTTP URLs).
- **Structured Outputs**: Supports `response_format: { "type": "json_object" }` and `json_schema`.

### 3.3 Image Generation — `POST /v1/images/generations`

Dispatches image generation to a ComfyUI node and persists generated images on the central server:

- `model`: `"comfyui:auto"` (auto-selects an available ComfyUI checkpoint/diffusion model) or `"comfyui:<model_name>"`.
- `size`: e.g., `"1024x1024"`, `"768x1024"`, `"1024x768"`.
- `response_format`:
  - `"url"` (default): Returns an authenticated download path (`/api/v1/artifacts/<artifact_id>`).
  - `"b64_json"`: Returns Base64-encoded image bytes inline.

### 3.4 SDK Integration Examples (Python & Node.js / TypeScript)

#### Python (`openai>=1.0`)

```python
import base64
from openai import OpenAI

client = OpenAI(
    base_url="http://<gcc-host>:5180/v1",  # or direct API port http://<gcc-host>:8088/v1
    api_key="gcc_api_YOUR_TOKEN",
)

# 1. Interactive chat with SSE streaming and realtime SLA
stream = client.chat.completions.create(
    model="auto",
    messages=[
        {"role": "system", "content": "You are a concise technical assistant."},
        {"role": "user", "content": "Write a 3-bullet launch summary for a noise-canceling headset."},
    ],
    temperature=0.7,
    max_tokens=512,
    stream=True,
    extra_headers={
        "X-GCC-SLA": "realtime",
        "X-GCC-Priority": "10",
    },
)
for chunk in stream:
    delta = chunk.choices[0].delta.content
    if delta:
        print(delta, end="", flush=True)

# 2. Multimodal vision analysis
with open("product.jpg", "rb") as f:
    b64_img = base64.b64encode(f.read()).decode("utf-8")

vision = client.chat.completions.create(
    model="ollama:qwen2.5vl:7b",  # replace with a vision model installed on your cluster
    messages=[
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "List three visual highlights of this product photo."},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}},
            ],
        }
    ],
)
print(vision.choices[0].message.content)

# 3. Image generation via ComfyUI
img_res = client.images.generate(
    model="comfyui:auto",
    prompt="minimalist studio product photography of wireless headphones on matte slate, soft rim light, 8k",
    size="1024x1024",
    response_format="url",
    extra_headers={"X-GCC-SLA": "interactive"},
)
print("Generated image URL:", img_res.data[0].url)
```

#### Node.js / TypeScript (`openai` npm package)

```ts
import OpenAI from "openai";

const client = new OpenAI({
  baseURL: "http://<gcc-host>:5180/v1",
  apiKey: process.env.GCC_API_TOKEN!,
});

// Interactive chat with automatic fallback models
const completion = await client.chat.completions.create(
  {
    model: "auto",
    messages: [
      { role: "system", content: "You are a helpful support assistant." },
      { role: "user", content: "Draft a short announcement for tomorrow's 8 PM livestream." },
    ],
    max_tokens: 400,
  },
  {
    headers: {
      "X-GCC-SLA": "realtime",
      "X-GCC-Fallback-Models": "ollama:qwen3:8b,lmstudio:qwen3-8b",
    },
  },
);
console.log(completion.choices[0].message.content);

// ComfyUI image generation
const image = await client.images.generate(
  {
    model: "comfyui:auto",
    prompt: "editorial architectural photo of a sunlit minimalist cafe in Tokyo, shallow depth of field",
    size: "1024x1024",
    response_format: "url",
  },
  { headers: { "X-GCC-SLA": "interactive" } },
);
console.log(image.data?.[0]?.url);
```

---

## 4. Native REST API (`/api/v1/*`)

Use the Native REST API when your application needs **asynchronous batch rendering**, **custom ComfyUI workflows (LoRA, IP-Adapter, ControlNet, img2img)**, **live SSE progress tracking**, **`Idempotency-Key` deduplication**, or **signed webhook callbacks**.

### Endpoint Overview

| Method | Path | Role | Description |
| --- | --- | --- | --- |
| `POST` | `/api/v1/text/generate` | `infer` | Native text/chat/vision generation with `wait: true/false`, scheduler options, idempotency, and webhooks |
| `POST` | `/api/v1/images/generate` | `infer` | Native image generation: txt2img, img2img, or custom ComfyUI `workflow` + `overrides` + `input_images` |
| `POST` | `/api/v1/jobs` | `infer` | Generic asynchronous job submission (text or image) |
| `GET` | `/api/v1/jobs` | `read` | List recent jobs (filterable by `status`, `source`, `limit`) |
| `GET` | `/api/v1/jobs/{job_id}` | `read` | Fetch full job status, progress, generated output, artifact metadata, and event timeline |
| `GET` | `/api/v1/jobs/{job_id}/stream` | `read` | SSE live stream of job state transitions, partial output, and terminal event |
| `POST` | `/api/v1/jobs/{job_id}/cancel` | `infer` | Cancel a queued job or request a safe-boundary cancel on a running job |
| `POST` | `/api/v1/jobs/{job_id}/retry` | `infer` | Retry a failed or cancelled job with its original prompt and parameters |
| `GET` | `/api/v1/artifacts/{artifact_id}` | `read` | Download raw generated image binary (PNG / JPEG / WebP / GIF) |
| `GET` | `/api/v1/models` | `read` | List cluster model catalog and availability |
| `GET` | `/api/v1/nodes` | `read` | List compute nodes with GPU VRAM, utilization, temperature, and loaded models |
| `GET` | `/api/v1/scheduler/state` | `read` | Inspect dynamic scheduler policy, dispatch plan, Fair-Share pressure, and node health scores |
| `POST` | `/api/v1/nodes/{node_id}/model-actions` | `admin` | Load or unload a model on a specific host |

### 4.1 Native Text Generation — `POST /api/v1/text/generate`

```bash
curl -sS -X POST "http://<gcc-host>:5180/api/v1/text/generate" \
  -H "Authorization: Bearer gcc_api_YOUR_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "auto",
    "messages": [
      {"role": "system", "content": "You are an editorial planner returning structured JSON."},
      {"role": "user", "content": "Propose three engineering blog topics for this week as a JSON object."}
    ],
    "response_format": {"type": "json_object"},
    "max_tokens": 600,
    "sla_class": "interactive",
    "wait": true
  }'
```

### 4.2 Native Image Generation & Custom ComfyUI Workflows — `POST /api/v1/images/generate`

#### Mode A: Prompt txt2img

```bash
curl -sS -X POST "http://<gcc-host>:5180/api/v1/images/generate" \
  -H "Authorization: Bearer gcc_api_YOUR_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "comfyui:auto",
    "prompt": "editorial street photography in Taipei at dusk, warm neon reflections, 35mm lens",
    "negative_prompt": "blurry, deformed hands, watermark, text",
    "width": 1024,
    "height": 1024,
    "steps": 24,
    "seed": 42026,
    "sla_class": "interactive",
    "wait": true
  }'
```

#### Mode B: Custom ComfyUI Workflow + `overrides` + `input_images`

For pipelines using ControlNet, IP-Adapter, custom LoRAs, or img2img, export the **API-format JSON** from ComfyUI into `workflow`, pass reference images in `input_images`, and dynamically inject node parameters via `overrides`:

```bash
curl -sS -X POST "http://<gcc-host>:5180/api/v1/images/generate" \
  -H "Authorization: Bearer gcc_api_YOUR_TOKEN" \
  -H "Content-Type: application/json" \
  -H "Idempotency-Key: creative-batch-20261128-shot01" \
  -d '{
    "model": "comfyui:auto",
    "name": "Creative Batch Shot 01",
    "input_images": [
      {
        "filename": "reference_subject.png",
        "b64_data": "<BASE64_ENCODED_PNG>"
      }
    ],
    "workflow": {
      "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["4", 1]}},
      "12": {"class_type": "LoadImage", "inputs": {"image": "reference_subject.png"}}
    },
    "overrides": {
      "6.inputs.text": "studio editorial portrait wearing autumn trench coat, softbox lighting",
      "3.inputs.seed": 991234
    },
    "sla_class": "batch",
    "webhook_url": "https://app.internal/api/hooks/gpu-job",
    "webhook_secret": "whsec_your_shared_secret",
    "wait": false
  }'
```

### 4.3 Downloading Generated Artifacts — `GET /api/v1/artifacts/{artifact_id}`

Completed image jobs return artifact metadata under `result.images`:

```json
{
  "simulated": false,
  "runtime": "comfyui",
  "task_type": "image_generate",
  "prompt_id": "a1b2c3d4-...",
  "seed": 42026,
  "total_duration_ms": 8420,
  "images": [
    {
      "artifact_id": "art_01J...",
      "url": "/api/artifacts/art_01J...",
      "api_url": "/api/v1/artifacts/art_01J...",
      "filename": "ComfyUI_00001_.png",
      "mime_type": "image/png",
      "size_bytes": 1482910,
      "width": 1024,
      "height": 1024
    }
  ]
}
```

Download the binary using `api_url` with your Bearer / `X-API-Key` token:

```bash
curl -sS -H "Authorization: Bearer gcc_api_YOUR_TOKEN" \
  "http://<gcc-host>:5180/api/v1/artifacts/art_01J..." \
  -o output.png
```

### 4.4 Asynchronous Jobs & SSE Progress Stream — `GET /api/v1/jobs/{job_id}/stream`

```bash
curl -N -H "Authorization: Bearer gcc_api_YOUR_TOKEN" \
  "http://<gcc-host>:5180/api/v1/jobs/<job_id>/stream"
```

The SSE stream pushes live status transitions (`queued` → `running` → `completed` / `failed` / `cancelled`) and text chunks, closing automatically once the job reaches a terminal state.

---

### 4.5 BreezyVoice — `POST /api/v1/dkol/tts/speech`

Submit `{"input":"你好","voice":"f3","speed":1.2}` with inference permissions. HTTP 202 returns a `job_id`. Poll `GET /api/v1/jobs/{job_id}` with the same source identity. On completion, download the 24 kHz mono PCM16 WAV from `GET /api/v1/artifacts/{result.audio.artifact_id}`. A host must advertise `dkol:breezyvoice`. The worker exits before the audio is returned.

## 5. Dynamic Scheduler Control Headers

Both the **OpenAI-compatible API (`/v1/*`)** and the **Native REST API (`/api/v1/*`)** accept scheduler control headers (the Native REST API also accepts the matching JSON body fields):

| HTTP Header | JSON Field | Allowed Values / Format | Description |
| --- | --- | --- | --- |
| `X-GCC-SLA` | `sla_class` | `realtime`, `interactive`, `standard`, `batch`, `background` | Scheduling urgency tier. Use `realtime` for live chat and `batch`/`background` for deferrable workloads (eligible for peak-tariff deferral) |
| `X-GCC-Priority` | `priority` | Integer (default `0`, higher runs first) | Fine-grained relative priority within the same SLA tier |
| `X-GCC-Deadline-Seconds` | `deadline_seconds` | Positive integer (seconds) | Soft deadline; urgency score automatically rises as the deadline approaches |
| `X-GCC-Preferred-Node` | `preferred_node_id` | Compute host `node_id` | Soft affinity for a preferred host without hard-locking out failover |
| `X-GCC-Fallback-Models` | `fallback_models` | Comma-separated model IDs (e.g. `ollama:qwen3:8b,lmstudio:qwen3-8b`) | Fallback candidates if the primary model is offline or its host is saturated |

---

## 6. Idempotency & Signed Webhooks

### 6.1 `Idempotency-Key` Deduplication

Attach an `Idempotency-Key` header (e.g., `content-job-20261128-001`) to `POST /api/v1/jobs`, `POST /api/v1/text/generate`, or `POST /api/v1/images/generate`:

- If a client retries due to a network timeout or transient error with the same key, the central API returns the **existing job** rather than enqueueing duplicate GPU work.
- Use a deterministic business key (such as `<workflow_id>-<step_id>`).

### 6.2 Asynchronous Webhooks & HMAC-SHA256 Verification

When a job reaches a terminal state (`completed`, `failed`, or `cancelled`), the backend posts the result to `webhook_url` in a background thread (automatically retrying on network errors and 5xx responses, not on 4xx).

**Webhook Headers:**

- `Content-Type: application/json`
- `X-GCC-Event`: `job.completed` | `job.failed` | `job.cancelled`
- `X-GCC-Job-Id`: Job ID
- `X-GCC-Signature`: `sha256=<hmac_sha256_hex>` (present whenever `webhook_secret` is supplied)

**Example Webhook Payload:**

```json
{
  "event": "job.completed",
  "timestamp": "2026-11-28T15:30:00+00:00",
  "job_id": "3c7b...",
  "status": "completed",
  "name": "Creative Batch Shot 01",
  "source": "api:content-pipeline",
  "model": "comfyui:auto",
  "node_id": "node-trx50",
  "error": null,
  "result": {
    "runtime": "comfyui",
    "images": [
      {
        "artifact_id": "art_01J...",
        "api_url": "/api/v1/artifacts/art_01J...",
        "filename": "ComfyUI_00001_.png",
        "mime_type": "image/png",
        "width": 1024,
        "height": 1024
      }
    ]
  }
}
```

#### Python (FastAPI / Flask) Signature Verification

```python
import hashlib
import hmac

def verify_gcc_signature(raw_body: bytes, header_sig: str, secret: str) -> bool:
    expected = "sha256=" + hmac.new(
        secret.encode("utf-8"),
        raw_body,
        hashlib.sha256,
    ).hexdigest()
    return hmac.compare_digest(expected, header_sig or "")
```

#### Node.js / TypeScript (Express / Fastify) Signature Verification

```ts
import crypto from "node:crypto";

export function verifyGccSignature(
  rawBody: Buffer,
  headerSig: string | undefined,
  secret: string,
): boolean {
  if (!headerSig) return false;
  const expected =
    "sha256=" + crypto.createHmac("sha256", secret).update(rawBody).digest("hex");
  const a = Buffer.from(expected, "utf8");
  const b = Buffer.from(headerSig, "utf8");
  return a.length === b.length && crypto.timingSafeEqual(a, b);
}
```

> **SSRF Protection**: For multi-tenant or internet-exposed deployments, set `GCC_WEBHOOK_BLOCK_PRIVATE=true` in `.env` to block webhook targets resolving to loopback, link-local, or private RFC 1918 IP ranges. Leave the default `false` when calling trusted LAN services.

---

## 7. LAN & Reverse-Proxy Deployment

### Option A: Same-Origin Frontend Proxy (`:5180`, Recommended)

The Web Console's Nginx container proxies `/v1/*`, `/api/v1/*`, `/api/*`, `/docs`, `/metrics`, and `/mcp` under one host and port:

- OpenAI SDK `base_url`: `http://<gcc-host>:5180/v1`
- Native REST API: `http://<gcc-host>:5180/api/v1/...`
- Interactive OpenAPI / Swagger UI: `http://<gcc-host>:5180/docs`

### Option B: Direct Backend API Port (`:8088`)

By default, the FastAPI backend binds only to `127.0.0.1:8088`. To accept LAN traffic directly on `:8088`, update `.env` and restart with `./scripts/start.sh`:

```dotenv
API_BIND_HOST=0.0.0.0
API_PORT=8088

# Enforce auth immediately at boot even before issuing GUI tokens
MCP_REQUIRE_AUTH=true
```

When exposing GPU Control Center over a shared network or the internet, always terminate TLS with a reverse proxy (Nginx, Caddy, Tailscale Serve, or Cloudflare Tunnel), enable `WEB_AUTH_PASSWORD` to protect the Web Console, and configure generous read timeouts (e.g., `proxy_read_timeout 600s;`) for long ComfyUI renders and SSE streams.
