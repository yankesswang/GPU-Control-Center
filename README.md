<div align="center">

# GPU Control Center

### Stop your AI agents, chatbots, and ComfyUI from fighting over your local GPUs.

One self-hosted **OpenAI · Anthropic · MCP gateway**, **Fair-Share scheduler**, and **power-cost ROI dashboard** for your existing **Ollama, LM Studio, ComfyUI, vLLM & llama.cpp** machines.

[![CI](https://github.com/yankesswang/GPU-Control-Center/actions/workflows/ci.yml/badge.svg)](https://github.com/yankesswang/GPU-Control-Center/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![APIs](https://img.shields.io/badge/API-OpenAI%20%2Fv1%20%2B%20Anthropic%20%2Fv1%2Fmessages-10A37F)](docs/external-api.en.md)
[![MCP Ready](https://img.shields.io/badge/MCP-23%20Tools%20%7C%20gpucc%20CLI%20%2B%20Skill-6E56CF)](docs/mcp.en.md)
[![Observability](https://img.shields.io/badge/Observability-TOU%20Power%20%2B%20Grafana-F46800)](deploy/grafana/dashboard.json)
[![Python + React](https://img.shields.io/badge/Stack-FastAPI%20%2B%20React%20%2B%20PG17-3776AB)](backend/requirements.txt)

**English** | [繁體中文](README.zh-TW.md)

[Try in 30s (No GPU)](#try-in-30-seconds-no-gpu-required) · [Quick Start](#self-hosted-quick-start-real-gpus) · [30-Second Examples](#use-it-your-way) · [Scheduling Algorithm](#how-the-dynamic-scheduling-algorithm-works) · [Benchmark](#reproducible-contention-benchmark) · [How It Compares](#how-it-compares) · [API Docs](docs/external-api.en.md) · [MCP Guide](docs/mcp.en.md)

</div>

---

<p align="center">
  <img src="docs/assets/demo.gif" alt="GPU Control Center — 20-Second Interactive Walkthrough" width="100%" />
</p>

### Visual Tour — All 5 Workspaces at a Glance

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/overview-dashboard.png" alt="Overview Dashboard — Live Multi-GPU Telemetry & Active Workloads" width="100%" />
      <p align="center"><sub><strong>1. Overview</strong> — Live multi-GPU load, wattage, VRAM, active ComfyUI/LLM workloads & system disk</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/models-workspace.png" alt="Models Workspace — Multi-Runtime Catalog, Categories & VRAM Fit" width="100%" />
      <p align="center"><sub><strong>2. Models</strong> — Unified LM Studio, Ollama & ComfyUI catalog with categories, drag-to-GPU & VRAM fit warnings</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/jobs-scheduler.png" alt="Jobs & Dynamic Fair-Share Scheduler Policy" width="100%" />
      <p align="center"><sub><strong>3. Fair-Share Scheduler</strong> — 7 routing policies, SLA tiers, host health scores & live Fair-Share pressure</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/scheduler-and-energy.png" alt="Electricity Cost & Local vs Cloud API Savings ROI" width="100%" />
      <p align="center"><sub><strong>4. Energy & Cloud ROI</strong> — Real TOU power bills, peak/off-peak chart & Local vs. Cloud API savings</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/hardware-history.png" alt="Hardware History — Thermal Curves, VRAM & Anomaly Alerts" width="100%" />
      <p align="center"><sub><strong>5. Hardware History</strong> — Long-term thermal, load & VRAM timelines with warn/critical guardrails</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/mcp-and-api-hub.png" alt="API & MCP Hub — Scoped RBAC Tokens & Client Snippets" width="100%" />
      <p align="center"><sub><strong>6. API & MCP Hub</strong> — 20+ API endpoints, 23 MCP tools, RBAC tokens & one-click Claude Code / SDK configs</sub></p>
    </td>
  </tr>
</table>

---

## Why GPU Control Center?

Running **Ollama**, **LM Studio**, **ComfyUI**, **vLLM**, and **llama.cpp** on 1–3+ local machines (like an **RTX Linux/Windows workstation + Mac Studio**) works great — until Claude Code, Cursor, chatbots, and overnight ComfyUI batches hit them at the same time.

| Without GPU Control Center | With GPU Control Center |
| :--- | :--- |
| Local GPU hits 95% VRAM or gets tied up by ComfyUI → every new request stalls or OOMs | **Dynamic scoring algorithm automatically overflows jobs to idle remote GPUs**, or falls back to healthy runtimes/models |
| Batch image workflows starve interactive chats and coding agents | **PostgreSQL Fair-Share SLA queue** + opt-in **Cooperative VRAM Handoff** keeps interactive work responsive |
| Hardcoding `:11434`, `:1234`, `:8188`, `:8000`, `:8080` across multiple hosts | **One `/v1` OpenAI + `/v1/messages` Anthropic + `/mcp` gateway** with `model: "auto"`, tool calling, embeddings & KV-cache affinity |
| Migrating weights or giving containers Docker-socket root access | **Keep your existing runtimes & model folders** — native agent (Linux / macOS / Windows) or agentless LAN/SSH discovery |
| Guessing why a job is stuck or what your GPUs cost on your power bill | **Explainable routing** (`/explain`, Dry-Run), **TOU power-bill & Cloud API ROI analytics**, and ready-to-import **Grafana** dashboard |

---

## Use It Your Way

### 1. Point Claude Code Directly at Your Local GPU Fleet (`/v1/messages`)
```bash
# Works out of the box — unknown claude-* aliases automatically resolve to your best local LLM
ANTHROPIC_BASE_URL=http://localhost:5180 \
ANTHROPIC_API_KEY=gcc_api_YOUR_TOKEN \
claude
```

### 2. Give AI Agents 23 RBAC MCP Tools + Built-in Agent Skill + `gpucc` CLI

| What you want to do (ask your agent or run in terminal) | MCP Tools (`read` / `infer` / `admin`) | `gpucc` CLI |
| :--- | :--- | :--- |
| **Inspect fleet**: GPU VRAM, temp, power, loaded models & slot holders | `list_nodes`, `list_models` (`read`) | `gpucc nodes`, `gpucc models --llm` |
| **Run local LLM**: single prompt or KV-cache sticky multi-turn chat | `run_inference`, `chat` (`infer`) | `cat err.log \| gpucc ask "root cause?" --no-think` |
| **Generate & view images**: run ComfyUI and return the image inline | `generate_image` → `get_artifact` (`infer` / `read`) | `gpucc image "homelab rack, studio light" -o out.png` |
| **Async & queue control**: submit batch jobs, wait, cancel, or retry | `submit_job`, `wait_for_job`, `cancel_job`, `retry_job` | `gpucc jobs`, `gpucc wait <id>`, `gpucc cancel <id>` |
| **Explain & simulate routing**: why is a job waiting? which host wins? | `explain_wait`, `simulate_dispatch`, `get_scheduler_state` | `gpucc explain <id>` |
| **Power bill, Cloud ROI & alerts**: kWh, TOU cost, savings & thermal alerts | `get_energy_analytics`, `get_hardware_events`, `get_hardware_analytics` | `gpucc energy --range 7d`, `gpucc hw events` |
| **Fleet admin**: load/unload models, switch default runtime, maintenance | `manage_model`, `set_default_runtime`, `set_node_maintenance` (`admin`) | `gpucc call manage_model ...` |

- **MCP Server (23 Tools · 3 Resources · 2 Prompts)** — Connects Claude Code, Cursor, Windsurf, Codex & Claude Desktop with RBAC-scoped tokens (`read` / `infer` / `admin`):
  ```bash
  claude mcp add --transport http gpu-control-center \
    http://<host>:8090/mcp \
    --header "Authorization: Bearer gcc_mcp_YOUR_TOKEN"
  ```
- **Built-in Agent Skill ([`skills/gpu-control-center/SKILL.md`](skills/gpu-control-center/SKILL.md))** — Drop into your Claude Code / Codex skills directory so agents automatically know *how* to operate shared GPUs safely: never bypass the central queue to hit `:11434`/`:8188` directly, pass `think=False` so reasoning models don't exhaust `max_tokens`, reuse `session_id` for KV-cache hits, call `get_artifact` to inspect generated images, and ask before unloading someone else's model.
- **`gpucc` CLI ([`mcp-package/`](mcp-package/))** — Zero-install terminal client (`uvx`) for shell pipes, cron scripts, or agents without MCP:
  ```bash
  alias gpucc='uvx --from "git+https://github.com/yankesswang/GPU-Control-Center.git#subdirectory=mcp-package" gpucc'
  cat error.log | gpucc ask "Explain the root cause in 3 bullets" --no-think
  gpucc image "isometric homelab server rack, glowing emerald LEDs" -o rack.png
  gpucc energy --range 7d
  gpucc explain <job_id>
  ```

### 3. Drop-In OpenAI SDK (Chat + Tool Calling + Embeddings + ComfyUI Images)
```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:5180/v1", api_key="gcc_api_YOUR_TOKEN")

# Chat + Tool Calling routed via Fair-Share SLA & KV-cache session affinity
reply = client.chat.completions.create(
    model="auto",
    messages=[{"role": "user", "content": "Explain Fair-Share GPU scheduling in 2 sentences."}],
    extra_headers={"X-GCC-SLA": "realtime", "X-GCC-Session-ID": "sess-demo"},
)

# Embeddings across Ollama, LM Studio, vLLM, or llama.cpp
vec = client.embeddings.create(model="auto", input="local RAG chunk")

# Image generation backed by ComfyUI
img = client.images.generate(model="comfyui:auto", prompt="minimalist dark workstation", size="1024x1024")
```

---

## Key Features

- **Unified Gateway (`/v1` + `/api/v1` + `/mcp`)**:
  - **OpenAI-compatible**: `/v1/models`, `/v1/chat/completions` (SSE streaming, multimodal vision, `json_object`/`json_schema`, **Tool Calling** `tools`/`tool_choice`, `"model": "auto"` + smart capability aliases `auto:coding` / `auto:reasoning` / `auto:vision` / `auto:fast`), **`/v1/embeddings`** (`float` & `base64`), and `/v1/images/generations` via ComfyUI.
  - **Anthropic-compatible**: **`POST /v1/messages`** (sync + SSE streaming, `thinking`, `tool_use`/`tool_result`, automatic `claude-*` alias fallback to local `auto`) + `/v1/messages/count_tokens`.
  - **Production REST & Python SDK**: Async jobs (`wait: false`), custom ComfyUI API workflows (`input_images` + `overrides`), live SSE (`/api/v1/jobs/{id}/stream`), `Idempotency-Key`, **HMAC-SHA256 signed webhooks** (`X-GCC-Signature`), and lightweight **`gpu-control-center-client` Python SDK** ([`client-package/`](client-package/)).
  - **Agent-Native MCP Hub**: **23 RBAC MCP tools** (`read`/`infer`/`admin`), 3 resources (`gpu://overview`, `gpu://nodes`, `gpu://models`), 2 prompts, Streamable HTTP + `uvx` stdio bridge (`mcp-package/`), `gpucc` CLI, and built-in Agent Skill.
- **Dynamic Fair-Share Scheduler & Live Dispatch Floor (Single PostgreSQL Source of Truth)**:
  - Combines **5 SLA classes** (`realtime` → `background`) & **priority bands**, **per-source Fair-Share weights**, wait aging, deadline urgency, SJF bias, **Peak-EWMA TTFT & throughput**, **KV-cache prefix / session locality**, **per-node & per-model circuit breakers**, **load failover**, **host responsiveness & disk guards** (RAM / Linux PSI / per-card VRAM / display-GPU / thermal / disk), **automatic bounded idle-model recovery**, and **explainable Dry-Run simulations** (`/explain`).
  - **Live 2D/3D Dispatch Floor** & plain-language **Step-by-Step Policy Console** to visualize active fleet routing, inspect dispatch logs, and tune scheduling goals.
- **Cross-Platform Multi-Runtime Workbench**:
  - Connects to existing **Ollama**, **LM Studio** (+ direct agent-managed `llama-server` GGUF replicas with measured VRAM tracking & optional MTP draft decoding), **ComfyUI**, **vLLM**, and **llama.cpp** across **Linux**, **macOS Apple Silicon**, and **Windows** — with zero-install LAN auto-discovery, agentless **SSH remote telemetry & runtime auto-start**, **per-GPU "Reserve for me" toggle**, drag-to-GPU placement, **manual unload anywhere**, safe **disk & model storage cleanup**, opt-in **Cooperative VRAM Handoff (`AUTO_VRAM_HANDOFF=true`)**, and per-host `scrypt` operation passwords.
- **Real Electricity Billing, Cloud Savings ROI, Hardware Telemetry & Grafana**:
  - **Flexible tariff engine**: Flat, 6-tier Progressive Block, and 2/3-tier Time-of-Use (TOU) with regional presets (`TW / US / EU / UK / JP / CN`), standing charges, VAT, 7×24 heatmaps, per-GPU/per-model attribution, and CSV export.
  - **Local Electricity vs. Cloud API Savings ROI**: Automatically compares completed local LLM tokens, embeddings, and ComfyUI images against editable USD reference API rates (OpenAI / Anthropic / Google presets or custom) right in the Monitor workspace and MCP `get_energy_analytics`.
  - **Hardware History, Sensor Alerts & Grafana**: Long-term GPU/CPU thermal & VRAM timelines, host sensor temperatures, in-console system notifications & Ops Log, plus **Prometheus `/metrics`** and ready-to-import [`deploy/grafana/dashboard.json`](deploy/grafana/dashboard.json).

---

## How the Dynamic Scheduling Algorithm Works

GPU Control Center is **not** a static round-robin proxy or manual dashboard. Every queued job is continuously scored against live cluster telemetry across **three stages**:

```text
Incoming Request (/v1, /v1/messages, /api/v1, /mcp)
  │
  ├─ Stage 1 · Safety & Health Admission Guards
  │    Blocks overloaded or unsafe hosts before dispatch: active slot lock (FOR UPDATE SKIP LOCKED),
  │    RAM / Linux memory PSI, per-card VRAM cold-load guard (bypassed when opt-in AUTO_VRAM_HANDOFF
  │    has idle cross-runtime VRAM to evict), GPU thermal hard limit, per-node & per-model circuit
  │    breakers, and peak-tariff deferral (automatically overridden when deadline_seconds is urgent).
  │
  ├─ Stage 2 · Multi-Factor Dynamic Scoring  (Score = Task Urgency + Node Fit)
  │    • Task Urgency: SLA tier (realtime → background) + Priority + Anti-starvation Aging
  │                    + Deadline EDF urgency - Multi-service Fair-Share pressure + SJF hint
  │    • Node Fit:     Warm VRAM hit / Single-card VRAM fit + KV-Cache & Session sticky affinity
  │                    + Peak-EWMA TTFT & observed tok/s + True Idleness + Thermal health + Reliability
  │    (Switchable across 7 presets: Balanced, Compute-First, Idle-First, Latency-First, Fair-Share, Warm, Eco)
  │
  └─ Stage 3 · Smart Cross-Host Overflow, Yield & Failover
       • Local GPU busy/full/hot? Automatically overflows to an idle compatible remote host first
         (never evicts local weights if another healthy host can run the job).
       • Slower host polls first? Yields within `route_reservation_s` to a materially better idle host.
       • Primary model missing or circuit-broken? Automatically fails over across `candidate_models`
         or `X-GCC-Fallback-Models` — and every decision is inspectable via `/explain` and Dry-Run.
```

| Real-World Scenario | What the Scheduler Algorithm Does Automatically |
| :--- | :--- |
| **Local RTX GPU is full (≥94% VRAM) or running ComfyUI** | Immediately overflows new LLM requests to an idle remote host (e.g., Mac Studio / second workstation) without stalling or evicting local models. |
| **Multi-turn chat (`X-GCC-Session-ID`) or shared RAG prompt** | Scores KV-cache prefix & session locality higher so follow-up turns stick to the host with warm KV cache. |
| **One runtime or model crashes 3 times in a row** | Opens a **per-model circuit breaker** (60s cooldown → half-open probe) and automatically routes to another healthy runtime or `fallback_models`. |
| **Nightly batch flood hits while Claude Code is active** | SLA + Fair-Share pressure puts `realtime` / `interactive` work ahead of `batch` while anti-starvation aging prevents batch jobs from starving forever. |

---

## Reproducible Contention Benchmark

Measured with `python3 scripts/benchmark_contention.py` against a single-slot **Simulated Demo Mode** worker (`model: demo.progress`, `balanced` policy, 13 concurrent mixed-SLA jobs: 3 `realtime` + 4 `interactive` + 6 `batch`, 8 simulated steps each — *explicitly simulated, not real GPU inference*):

| App Source | SLA Class | Priority | Submitted | Completed | Failed | Queue Wait p50 | Queue Wait p95 | E2E p50 | E2E p95 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `app-chat` | `realtime` | 9 | 3 | 3 | 0 | **3.72 s** | **3.75 s** | 7.77 s | 7.79 s |
| `app-image` | `interactive` | 5 | 4 | 4 | 0 | **3.82 s** | **4.53 s** | 7.86 s | 8.57 s |
| `app-nightly` | `batch` | 1 | 6 | 6 | 0 | 39.15 s | 48.24 s | 43.19 s | 52.28 s |

> Interactive/realtime jobs waited **10.5× less** (p50) than background batch flood traffic with zero failures. Reproduce locally in 60 seconds: `./scripts/demo.sh && python3 scripts/benchmark_contention.py` (or pass `--model ollama:<your-model>` to benchmark your real GPUs).

---

## How It Compares

| Capability | **GPU Control Center** | llama-swap | LiteLLM | GPUStack | gpuq |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Keep existing Ollama / LM Studio / ComfyUI / vLLM installs | ✅ | ✅ | ⚠️ *(proxy only)* | ❌ *(managed)* | ✅ |
| Multi-host & cross-OS (Linux + macOS + Windows) | ✅ | ❌ | ❌ | ✅ | ❌ *(Linux)* |
| OpenAI `/v1` + Anthropic `/v1/messages` + ComfyUI API | ✅ | ⚠️ *(OpenAI)* | ⚠️ *(LLM only)* | ⚠️ *(OpenAI)* | ❌ *(pass-through)* |
| Dynamic Fair-Share queue, SLA, KV-cache & auto-overflow | ✅ *(1 slot/host)* | ❌ | ⚠️ *(rate limits)* | ✅ | ⚠️ *(per-GPU lease)* |
| Built-in RBAC MCP Server (23 tools) + `gpucc` CLI + Skill | ✅ | ❌ | ⚠️ *(MCP gateway)* | ❌ | ❌ |
| Explainable routing (`/explain` & Dry-Run simulator) | ✅ | ❌ | ❌ | ❌ | ❌ |
| Real TOU electricity bills, Cloud ROI & Grafana JSON | ✅ | ❌ | ⚠️ *(API spend)* | ⚠️ *(GPU metrics)* | ❌ |
| Per-GPU multi-slot VRAM packing / hard reservation | ❌ *(1 slot/host)* | ❌ | ❌ | ✅ | ✅ |

> **Legend**: ✅ Built-in · ⚠️ Partial / different layer · ❌ Not a primary focus.  
> **Best fit**: Pick **GPU Control Center** if you already run Ollama, LM Studio, ComfyUI, vLLM, or llama.cpp across 1–3+ machines and want one smart gateway + Fair-Share queue + power-cost dashboard without migrating models into a heavy cluster orchestrator.

---

## Try in 30 Seconds (No GPU Required)

Explore the full Web Console, Dynamic Scheduler, Energy & Cloud ROI dashboard, API/MCP Hub, and `/metrics` immediately with the built-in simulated worker:

```bash
git clone https://github.com/yankesswang/GPU-Control-Center.git
cd GPU-Control-Center
./scripts/demo.sh    # or: make demo
```

Open **`http://localhost:5180`**. *(Demo Mode sets `ENABLE_DEMO=true` and labels all simulated nodes, metrics, and runs with `simulated: true`. Stop cleanly with `./scripts/stop.sh`.)*

---

## Self-Hosted Quick Start (Real GPUs)

### 1. Start the Central Stack
Requires Docker Compose v2+ and Python 3.10+ (no host Node.js required).

```bash
# Option A — Build from source
git clone https://github.com/yankesswang/GPU-Control-Center.git
cd GPU-Control-Center
./scripts/start.sh

# Option B — Pre-built GHCR images (fastest pull-and-run)
python3 scripts/ensure_env.py
docker compose -f compose.ghcr.yaml pull
docker compose -f compose.ghcr.yaml up -d
```

| Service | Default URL | Notes |
| :--- | :--- | :--- |
| **Web Console (GUI)** | `http://localhost:5180` | Bilingual (`EN` / `繁體中文`) 5-workspace console |
| **OpenAI / Anthropic / REST** | `http://localhost:5180/v1` · `:5180/api/v1` | Same-origin Nginx proxy (direct API `:8088`) |
| **Swagger / OpenAPI** | `http://localhost:5180/docs` | Interactive API reference |
| **MCP Endpoint** | `http://localhost:8090/mcp` or `:5180/mcp` | Streamable HTTP (`GET :8090/health`) |
| **Prometheus Metrics** | `http://localhost:8088/metrics` or `:5180/metrics` | Import [`deploy/grafana/dashboard.json`](deploy/grafana/dashboard.json) |

### 2. Install the Native Host Agent (Linux / macOS Apple Silicon / Windows)
Confirm your local runtime URLs in `.env` (`OLLAMA_URL`, `LMSTUDIO_URL`, `COMFYUI_URL`, optional `VLLM_URL`, `LLAMACPP_URL`, `AUTO_VRAM_HANDOFF`), then install the native agent (no Docker socket required):

```bash
# Linux (NVIDIA + systemd --user)
./scripts/install-host-agent.sh

# macOS Apple Silicon (LaunchAgent + unified memory telemetry)
./scripts/install-host-agent-macos.sh
```
```powershell
# Windows (PowerShell + Scheduled Task + NVIDIA telemetry)
.\scripts\install-host-agent-windows.ps1
```

**Add more hosts in seconds**:
- **Zero-install LAN discovery**: Web Console → **Compute Hosts → Add Host** → enter IP (probes `:1234`, `:11434`, `:8188`, `:8000`, `:8080` in parallel).
- **Agentless SSH onboarding & telemetry**: Overview → **Add Device** (private IPv4 + SSH port 22 with host fingerprint verification) or **Set Up Remote Connection** (managed Ed25519 keypair + `known_hosts`) — monitors Linux, macOS, and Windows hardware telemetry and can start registered services (`ollama`, `comfyui`, etc.) without installing a remote agent; passwords are not saved by default, and remote consoles require HTTPS + Web Auth.
- **Remote native agent**: Forward `:8088` over SSH or Tailscale and run `./scripts/connect-host.sh http://127.0.0.1:8088 gpu-worker-02`.

### 3. Connect Clients (Cursor, Claude Desktop, Grafana)

<details>
<summary><strong>Copy-paste configs for Cursor/Windsurf, Claude Desktop (uvx), Prometheus & Optional Web Auth</strong></summary>

#### Cursor / Windsurf
```json
{
  "mcpServers": {
    "gpu-control-center": {
      "url": "http://<host>:8090/mcp",
      "headers": { "Authorization": "Bearer gcc_mcp_YOUR_TOKEN" }
    }
  }
}
```

#### Claude Desktop (`uvx` stdio bridge — zero Docker on client)
```json
{
  "mcpServers": {
    "gpu-control-center": {
      "command": "uvx",
      "args": [
        "--from",
        "git+https://github.com/yankesswang/GPU-Control-Center.git#subdirectory=mcp-package",
        "gpu-control-center-mcp"
      ],
      "env": {
        "GPU_CONTROL_CENTER_MCP_URL": "http://<host>:8090/mcp",
        "GPU_CONTROL_CENTER_MCP_TOKEN": "gcc_mcp_YOUR_TOKEN"
      }
    }
  }
}
```

#### Prometheus (`prometheus.yml`) + Grafana
```yaml
scrape_configs:
  - job_name: "gpu-control-center"
    metrics_path: /metrics
    scrape_interval: 15s
    # Optional: set METRICS_API_KEY in .env
    authorization:
      credentials: "your-metrics-api-key"
    static_configs:
      - targets: ["127.0.0.1:8088"]
```
Then import [`deploy/grafana/dashboard.json`](deploy/grafana/dashboard.json) in Grafana.

#### Optional Web Console Auth (`.env`)
```dotenv
WEB_AUTH_USERNAME=admin
WEB_AUTH_PASSWORD=change-me-to-a-strong-password
WEB_AUTH_TTL_SECONDS=43200
```
Before exposing beyond loopback, issue an RBAC token (or set `MCP_REQUIRE_AUTH=true`), configure `MCP_ALLOWED_HOSTS`, and enable `GCC_WEBHOOK_BLOCK_PRIVATE=true`. See [SECURITY.md](SECURITY.md).

</details>

---

## Architecture

```text
┌────────────────────────────────────┐   ┌─────────────────────────────────────┐   ┌───────────────────────┐
│  Apps & Coding Agents              │   │  AI Agents & Terminal               │   │  Prometheus / Grafana │
│  OpenAI (/v1) · Anthropic (/v1/    │   │  Claude Code · Cursor · Codex       │   │  GET /metrics +       │
│  messages) · REST /api/v1 · Hooks  │   │  MCP (23 Tools) · gpucc CLI · Skill │   │  dashboard.json       │
└─────────────────┬──────────────────┘   └──────────────────┬──────────────────┘   └───────────┬───────────┘
                  │ Bearer / X-API-Key (RBAC)               │ Streamable HTTP / uvx            │
                  ▼                                         ▼                                  ▼
┌──────────────────────────────┐       ┌──────────────────────────────────┐      ┌────────────────────┐
│  React + TS Bilingual Web UI │──────▶│  FastAPI Central API (:8088)     │◀─────│  MCP Server        │
│  (Nginx :5180 — same-origin  │ /api  │  Dynamic Scheduler (EWMA/KV/CB)  │ HTTP │  (:8090/mcp)       │
│   /api, /v1, /mcp, /metrics) │ /v1   │  OpenAI + Anthropic + REST ·     │      └────────────────────┘
│  5 Workspaces · Optional Auth│       │  Energy & Cloud ROI · SSH · Disk │
└──────────────────────────────┘       └────────────────┬─────────────────┘
                                                        │ SQLAlchemy + Alembic (0001–0034)
                                                        ▼
                                       ┌──────────────────────────────────┐
                                       │  PostgreSQL 17 (:5440)           │
                                       │  Queue · Leases · Telemetry ·    │
                                       │  Tokens (SHA-256) · Energy       │
                                       └────────────────┬─────────────────┘
                                                        │ Heartbeat / Claim / Report (X-Agent-Token)
                                       ┌────────────────┴────────────────┐
                                       ▼                                 ▼
                       ┌──────────────────────────────────┐     ┌──────────────────────────────────┐
                       │  Cross-Platform Native Agent     │     │  Remote / LAN Hosts              │
                       │  Linux · macOS Apple Silicon ·   │     │  Zero-install LAN Discovery      │
                       │  Windows — Ollama, LM Studio,    │     │  Persistent Ed25519 SSH Telemetry│
                       │  ComfyUI, vLLM, llama.cpp        │     │  or SSH-Tunneled Native Agent    │
                       └──────────────────────────────────┘     └──────────────────────────────────┘
```

---

## Honest Execution & Security Boundaries

We are upfront about what GPU Control Center guarantees — and what it does **not** claim:

- **One managed slot per host**: Grants **1 active slot per compute host** for clean mutual exclusion around model loads/unloads and inference; does **not** claim hard VRAM reservation or multi-slot packing.
- **Cooperative VRAM Handoff (`AUTO_VRAM_HANDOFF=true`)**: Opt-in best-effort idle eviction between Ollama and ComfyUI; never interrupts an active ComfyUI queue.
- **Host guards & bounded idle recovery**: Admission guards (RAM, Linux PSI, per-card VRAM, display-GPU, thermal) and fail-closed idle recovery protect host stability without killing running jobs or unmanaged external processes.
- **Cloud Savings ROI is an estimate**: Compares recorded local tokens and images against USD reference API rates set in the tariff dialog, excluding maintenance and simulated runs by default.
- **Simulated Demo Mode**: Always explicitly marked `simulated: true`.
- **Safe Linux shutdown**: Always stop with `./scripts/stop.sh` (`make down`); never restart a shared Docker daemon.

Full operational and security details: **[Execution & Security Boundaries](docs/architecture-boundaries.md)** · **[SECURITY.md](SECURITY.md)** · **[External API Guide](docs/external-api.en.md)** · **[MCP Guide](docs/mcp.en.md)**.

---

## Development, Testing & Project Structure

```bash
./scripts/start.sh                      # Start central services (+ native host agent if installed)
./scripts/stop.sh                       # Safely stop services while preserving PostgreSQL volumes
make test                               # Isolated PostgreSQL unit & integration tests
make test-mcp                           # Live MCP -> Central API -> Worker smoke test
python3 scripts/benchmark_contention.py # Reproducible multi-app SLA contention benchmark
```

<details>
<summary><strong>Repository layout</strong></summary>

```text
frontend/                          React + TypeScript + Vite 5-workspace bilingual Web Console + Nginx proxy
backend/app/routers/               FastAPI domain routers (nodes, jobs, scheduling, energy, hardware, mcp_tokens, agent_api, system)
backend/app/external_api/          OpenAI (/v1/*), Anthropic (/v1/messages), and Native REST (/api/v1/*) gateway package
backend/app/scheduler/             Dynamic Fair-Share scheduler (dispatch, evaluation, policy, throughput, cache, node_state, insight)
backend/app/mcp_server.py          MCP Server (23 Tools, 3 Resources, 2 Prompts, RBAC auth)
backend/app/agent.py               Cross-platform native host agent (Linux/macOS/Windows)
backend/app/runtimes.py            Ollama streaming inference, tool calling, embeddings & residency verification
backend/app/services.py            LM Studio inference/tool calling/model control & ComfyUI execution/cache control
backend/app/openai_runtimes.py     vLLM & llama.cpp (llama-server) chat, tool calling & embedding adapters
backend/app/local_runtime.py       Direct GGUF / ComfyUI disk discovery & agent-managed llama-server execution
backend/app/energy.py              GPU power sampling, TOU tariff billing, Cloud API savings ROI & reconciliation
backend/app/metrics.py             Prometheus /metrics exposition collector
backend/migrations/                Alembic PostgreSQL migrations (0001–0034)
mcp-package/                       Standalone MCP stdio bridge & `gpucc` CLI (`gpu-control-center-mcp`)
client-package/                    Lightweight Python client SDK (`gpu-control-center-client`) with idempotent job helpers
skills/gpu-control-center/         Built-in Claude Code / Codex Agent Skill (`SKILL.md`)
deploy/grafana/dashboard.json      Ready-to-import Grafana dashboard for Prometheus `/metrics`
integrations/comfyui/              Optional ComfyUI internal VRAM & loaded-model telemetry extension
scripts/                           Start/stop/demo, Linux/macOS/Windows installers, contention benchmark
docs/                              External API, MCP, and Execution Boundary guides (EN & 繁體中文)
```

</details>

Contributions are welcome — see **[CONTRIBUTING.md](CONTRIBUTING.md)**.

---

## License

Released under the **[MIT License](LICENSE)** — Copyright © 2026 yankesswang.
