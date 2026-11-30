<div align="center">

# GPU Control Center

**The Self-Hosted Control Plane for Local GPUs — Unified OpenAI & MCP Gateway, Fair-Share Scheduler, and Power Cost Dashboard for Ollama, LM Studio, ComfyUI, vLLM, and llama.cpp across Linux, macOS Apple Silicon, and Windows.**

[![CI](https://github.com/yankesswang/GPU-Control-Center/actions/workflows/ci.yml/badge.svg)](https://github.com/yankesswang/GPU-Control-Center/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](backend/requirements.txt)
[![React + TypeScript](https://img.shields.io/badge/Frontend-React%20%2B%20TypeScript-61DAFB?logo=react&logoColor=black)](frontend/package.json)
[![MCP Ready](https://img.shields.io/badge/MCP-17%20Tools%20%7C%20Streamable%20HTTP%20%2B%20uvx-6E56CF)](docs/mcp.en.md)
[![OpenAI Compatible](https://img.shields.io/badge/API-OpenAI%20%2Fv1%20%2B%20ComfyUI-10A37F)](docs/external-api.en.md)

**English** | [繁體中文](README.zh-TW.md)

[Quick Start](#quick-start) · [Key Features](#key-features) · [How It Compares](#how-it-compares) · [External API Docs](docs/external-api.en.md) · [MCP Guide](docs/mcp.en.md)

</div>

---

<p align="center">
  <img src="docs/assets/demo.gif" alt="GPU Control Center — 20-Second Interactive Walkthrough" width="100%" />
</p>

<details>
<summary><strong>Static high-resolution screenshots: Overview, Electricity Cost Analytics, and API / MCP Hub</strong></summary>
<br />
<p align="center">
  <img src="docs/assets/overview-dashboard.png" alt="GPU Control Center — Overview Dashboard" width="100%" />
</p>
<p align="center">
  <img src="docs/assets/scheduler-and-energy.png" alt="Dynamic Fair-Share Scheduler & Electricity Cost Dashboard" width="100%" />
</p>
<p align="center">
  <img src="docs/assets/mcp-and-api-hub.png" alt="API & MCP Hub — Scoped RBAC Tokens and One-Click Client Snippets" width="100%" />
</p>
</details>

---

## Why GPU Control Center?

If you run 1–3+ local GPU workstations or hybrid fleets (e.g., an **RTX Linux/Windows box + Mac Studio**) with **Ollama**, **LM Studio**, **ComfyUI**, **vLLM**, and **llama.cpp**, everything works fine — until multiple apps and AI coding agents start hitting them at once:

- **No more GPU collisions or silent queue starvation** — Route chatbots, batch image workflows, and coding agents (Claude Code, Cursor, Codex) through **one PostgreSQL-backed central queue** with SLA tiers, Fair-Share app weights, Peak-EWMA TTFT & KV-cache prefix routing, circuit breakers, host responsiveness guards, bounded idle-model recovery, and opt-in **Cooperative VRAM Handoff (`AUTO_VRAM_HANDOFF=true`)** instead of letting background jobs stall interactive requests.
- **Keep your existing runtimes & model folders** — Connects directly to the **Ollama**, **LM Studio** (plus direct agent-managed `llama-server` GGUF execution), **ComfyUI**, **vLLM**, and **llama.cpp (`llama-server`)** instances you already run (locally or over LAN, across Linux, macOS Apple Silicon, and Windows), with persistent **SSH Key remote telemetry** and safe **disk & model file storage management**. No proprietary model format, no moving weights, and no Docker socket mounting required.
- **Built for both Apps (`/v1`) and AI Agents (`/mcp`)** — Give backend apps an OpenAI-compatible API (+ native ComfyUI workflow & webhook endpoints) and give coding agents **17 RBAC-scoped MCP tools**, all governed by the exact same scheduler and visible in one live UI.
- **Know what your GPUs are actually costing you** — Track real-time wattage, Time-of-Use (TOU) electricity bills, per-GPU / per-model cost attribution, thermal anomalies, and export live metrics straight to Prometheus & Grafana via `/metrics`.

---

## Key Features

### 1. Unified OpenAI (`/v1`) + ComfyUI + Native REST API (`/api/v1`)
- **Drop-in OpenAI compatibility**: `GET /v1/models`, `POST /v1/chat/completions` (SSE streaming, multimodal vision via Base64 data URLs, `json_object` / `json_schema` structured outputs, cross-runtime dynamic `"model": "auto"` and unprefixed model routing), and `POST /v1/images/generations` backed by ComfyUI.
- **Native REST for production workflows**: Submit async jobs (`wait: false`), run **custom ComfyUI API-format workflows** with `input_images` + dynamic `overrides`, stream live status over SSE (`/api/v1/jobs/{id}/stream`), prevent duplicate GPU work with `Idempotency-Key`, and receive **HMAC-SHA256 signed webhooks** (`X-GCC-Signature`) on completion.
- **Per-request scheduling & locality headers**: Control `X-GCC-SLA`, `X-GCC-Priority`, `X-GCC-Deadline-Seconds`, `X-GCC-Preferred-Node`, `X-GCC-Fallback-Models`, and `X-GCC-Session-ID` (for session-sticky / KV-cache prefix locality) right from the standard OpenAI SDK.
- Full reference: **[External API Guide (EN)](docs/external-api.en.md)** | **[繁體中文](docs/external-api.md)**.

### 2. Agent-Native MCP Hub
- **17 MCP Tools**, **3 MCP Resources** (`gpu://overview`, `gpu://nodes`, `gpu://models`), and **2 Prompts** (`cluster_health_check`, `run_local_llm`).
- **Flexible transports**: Streamable HTTP (`/mcp` and same-origin `:5180/mcp`), Legacy SSE (`/sse`), and a standalone **`uvx` stdio bridge** ([`mcp-package/`](mcp-package/) → `gpu-control-center-mcp`) so Claude Desktop or stdio-only clients connect with zero local Docker setup.
- **Scoped RBAC Bearer tokens**: Issue `read` / `infer` / `admin` tokens scoped to `api`, `mcp`, or both. Plaintext keys are displayed once and stored only as **SHA-256 hashes**; every request automatically locks job `source` to the token's `source_tag` for accurate Fair-Share accounting.
- Full reference: **[MCP Integration Guide (EN)](docs/mcp.en.md)** | **[繁體中文](docs/mcp.md)**.

### 3. Dynamic Fair-Share Scheduler
- **Single source of truth**: Web Console, OpenAI `/v1`, Native REST `/api/v1`, MCP, and Host Agents all share one FastAPI + PostgreSQL queue and lease table.
- **Multi-factor dynamic routing**: Combines **5 SLA classes** (`realtime` / `interactive` / `standard` / `batch` / `background`), **per-source Fair-Share weights**, **wait aging**, **deadline urgency**, **Shortest-Job-First (SJF)** bias, **hardware compute ratings + empirical Peak-EWMA throughput & Time-To-First-Token (TTFT)**, **true host idleness** (active slot, peak/avg GPU util, external VRAM, CPU/RAM, ComfyUI queue), **three-tier model & VRAM capacity fit**, **GPU thermal protection**, and **peak-tariff deferral** for deferrable batch work.
- **Session-sticky & KV-cache prefix locality**: Routes multi-turn sessions (`X-GCC-Session-ID` / `session_id`) and shared prompt prefixes to hosts where the model and KV cache are still warm (`weight_cache_affinity`).
- **Per-node & per-model circuit breakers**: Tracks consecutive failure streaks (`closed` → `open` → `half_open`, default 3 failures / 60s cooldown) to automatically route around unhealthy hosts or failing models while keeping unload/load/delete control actions unblocked.
- **Host responsiveness guards & automatic idle-model recovery**: Defers new inference/loads under RAM, Linux memory PSI, per-card VRAM, display-GPU, or thermal pressure, and (when `auto_resource_recovery=true`) centrally schedules bounded `scheduler-recovery` unloads for idle agent-owned `llama-server` models or idle ComfyUI caches after `recovery_idle_s` (30s default).
- **Explainable by design**: Run **Dry-Run dispatch simulations** (`simulate_dispatch`) and inspect `/api/jobs/{id}/explain` to see exact host rankings, slot holders, and blocking reasons without fabricating fake ETAs.
- **Safe lease & cancel semantics**: Unreachable/ambiguous jobs transition to `unknown` while holding the slot (no blind double-dispatch); running cancellations wait for generation boundaries and model release verification.

### 4. Multi-Host, Cross-Platform & Multi-Runtime Workbench
- **5-workspace minimal dark workbench**: Streamlined bilingual (`EN` / `繁體中文`) console across **Overview**, **Models**, **Jobs** (Queue + Scheduler), **Monitor** (Hardware History + Energy), and **API & MCP** — with inline **custom host names** (persisted across heartbeats) and custom host ordering.
- **5 Supported Runtimes + Direct `llama-server` GGUF Execution**: **Ollama**, **LM Studio** (plus direct GGUF discovery & agent-managed `llama-server` per-GPU launching), **ComfyUI**, **vLLM**, and **llama.cpp (`llama-server`)** — automatic installed & loaded model discovery, **categories, sorting, aliases, user-editable model notes & tags**, hide/unhide, default runtime switching, and **drag-to-GPU / per-GPU picker (`gpu_indices`)** load/unload targeting for LM Studio & ComfyUI (while vLLM and external llama.cpp appear cleanly as server-managed endpoints).
- **Cross-Platform Native Host Agent & Persistent SSH Telemetry**: Run full local telemetry and execution on **Linux** (NVIDIA + `systemd --user`), **macOS Apple Silicon** (`./scripts/install-host-agent-macos.sh` via LaunchAgent with unified memory telemetry), and **Windows** (`scripts/install-host-agent-windows.ps1` via PowerShell / Scheduled Task) — or monitor remote Linux/macOS/Windows hosts agentlessly via **persistent Ed25519 SSH Key auto-connect**.
- **Zero-install LAN Auto-Discovery**: Enter a host IP in the GUI to probe ports `1234` (LM Studio), `11434` (Ollama), `8188` (ComfyUI), `8000` (vLLM), and `8080` (llama.cpp) in parallel.
- **Disk Usage & Safe Model File Storage Management**: Click any host's **System Disk** to inspect capacity, free space, and LM Studio / ComfyUI model files sorted by size (locally via native agent or remotely over SSH), with centrally-queued deletion requiring confirmation, host unlock, runtime idleness, and SHA-256 file identity verification.
- **Opt-In Cooperative VRAM Handoff (`AUTO_VRAM_HANDOFF=true`)**: Automatically unloads idle Ollama models before running a ComfyUI job and frees idle ComfyUI VRAM cache before LLM inference on the same host (never interrupts an active ComfyUI queue; explicitly cooperative idle eviction rather than hard VRAM reservation).
- **Per-host operation password**: Protect model load/unload and disk deletions on sensitive workstations with `scrypt`-hashed host passwords, signed `HttpOnly` sessions, and brute-force rate limiting.

### 5. Electricity Cost Accounting, Hardware History & Prometheus `/metrics`
- **Flexible electricity tariff engine**: Supports **Flat Rate**, **Progressive Tiered / Block Rates** (monthly or bi-monthly cycles with optional household baseline kWh), and **2-Tier / 3-Tier Multi-Window Time-of-Use (TOU)** (weekday / Saturday / Sunday schedules, customizable summer months, optional separate non-summer schedules), plus **fixed monthly standing charges**, **VAT / tax rates**, any **ISO-4217 currency**, one-click **regional presets** (`TW / US / EU / UK / JP / CN`), and `.env` initial defaults (`TARIFF_PRESET`, `TARIFF_CURRENCY`, etc.). Calculates kWh, cost, and CO₂ from live GPU power draw + PUE + host idle baseline, with **7×24 heatmaps**, per-GPU / per-model cost attribution, real utility bill reconciliation, and CSV export.
- **Long-term hardware history**: Tracks GPU temperature, fan, VRAM, clocks, power, and host CPU/RAM trends with automatic anomaly detection (over-temp / high VRAM) and ops event logs.
- **Prometheus `/metrics`**: Built-in Prometheus exposition endpoint (`GET /metrics`, optionally guarded by `METRICS_API_KEY`) ready for homelab Grafana dashboards and Alertmanager.

---

## How It Compares

Every tool in the local GPU ecosystem optimizes for a different layer. Here is an honest, factual comparison based on documented capabilities:

| Project | Primary Focus | Local Runtimes | OpenAI `/v1` + ComfyUI API | Built-in MCP Server (RBAC) | Fair-Share Queue & Dry-Run Explain | Power / TOU Cost & Prometheus |
| --- | --- | --- | --- | --- | --- | --- |
| **GPU Control Center** | Multi-app & multi-agent control plane for 1–3+ local/hybrid GPU hosts (Linux, macOS, Windows) | Ollama, LM Studio, ComfyUI, vLLM, llama.cpp *(existing installs)* | OpenAI `/v1` + Native ComfyUI workflows & webhooks | 17 tools, 3 resources, `read`/`infer`/`admin` + `uvx` bridge | Central PG queue, SLA, Fair-Share, Peak-EWMA TTFT, KV-cache affinity, circuit breaker, host guards & idle recovery *(1 slot/host)* | Built-in TOU billing, heatmaps & `/metrics` |
| **llama-swap** | Lightweight on-demand process switcher / proxy | llama.cpp, Ollama, ComfyUI, arbitrary CLI servers | OpenAI proxy for configured backends | — | Model swap / TTL / groups (no multi-host Fair-Share queue) | — |
| **LiteLLM** | Multi-provider LLM API gateway & spend proxy | Cloud APIs + local OpenAI-compatible endpoints | Extensive LLM API gateway (not a local GPU/ComfyUI host manager) | MCP gateway features | Rate limits / routing / fallbacks (no physical GPU lease/thermals) | Token spend tracking & Prometheus |
| **GPUStack** | Full GPU cluster & model deployment platform | Managed vLLM, llama-box, VoxBox, etc. | OpenAI-compatible API | — | Multi-node placement & autoscaling (heavier cluster footprint) | Cluster GPU monitoring |
| **gpuq** | Linux multi-GPU VRAM lease & HTTP gate | Ollama, vLLM, ComfyUI via HTTP gate / lease API | Passes through to native services | — | Per-GPU VRAM accounting, priority classes & cooperative yield | — |

> **When to pick GPU Control Center**: You already run Ollama, LM Studio, ComfyUI, vLLM, and/or llama.cpp on 1–3+ machines (including hybrid Mac Studio + RTX Linux/Windows setups), want a single OpenAI + MCP + ComfyUI gateway with transparent Fair-Share queueing, and want homelab-grade observability (power bills, thermal history, Prometheus) without migrating your models into a heavy cluster orchestrator.

---

## Architecture

```text
┌──────────────────────────────────┐   ┌──────────────────────────────────┐   ┌───────────────────────┐
│  External Apps & Pipelines       │   │  AI Agents & Coding IDEs         │   │  Prometheus / Grafana │
│  OpenAI SDK (/v1) · REST /api/v1 │   │  Claude Code · Cursor · Codex ·  │   │  GET /metrics         │
│  Webhooks · SSE · Idempotency    │   │  Claude Desktop (uvx bridge)     │   │  (METRICS_API_KEY)    │
└────────────────┬─────────────────┘   └────────────────┬─────────────────┘   └───────────┬───────────┘
                 │ Bearer / X-API-Key                   │ Streamable HTTP (/mcp)          │
                 │ (RBAC: read / infer / admin)         │ or stdio bridge                 │
                 ▼                                      ▼                                 ▼
┌──────────────────────────────┐       ┌──────────────────────────────────┐      ┌────────────────────┐
│  React + TS Bilingual Web UI │──────▶│  FastAPI Central API (:8088)     │◀─────│  MCP Server        │
│  (Nginx :5180 — same-origin  │ /api  │  Dynamic Scheduler (EWMA/KV/CB)  │ HTTP │  (:8090/mcp)       │
│   /api, /v1, /mcp, /metrics) │ /v1   │  SSH Telemetry · Storage · /v1 · │      └────────────────────┘
│  5 Workspaces · Optional Auth│       │  /api/v1 · /metrics · Energy     │
└──────────────────────────────┘       └────────────────┬─────────────────┘
                                                        │ SQLAlchemy + Alembic (0001–0021)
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
                       │  Linux (systemd + NVIDIA)        │     │  Zero-install LAN Discovery      │
                       │  macOS Apple Silicon (LaunchAgent│     │  (:1234/:11434/:8188/:8000/:8080)│
                       │  + Unified Memory) · Windows PS1 │     │  Persistent SSH Key Telemetry    │
                       │  Ollama / LM Studio / ComfyUI /  │     │  (Linux/macOS/Windows) or        │
                       │  vLLM / llama.cpp · Disk Storage │     │  SSH Tunnel Native Agent         │
                       └──────────────────────────────────┘     └──────────────────────────────────┘
```

---

## Quick Start

### Path 1: Try in 30 Seconds — Demo Mode (No NVIDIA GPU Required)

Explore the full Web Console, Dynamic Scheduler, Fair-Share queue, Energy dashboard, API & MCP Hub, and Prometheus `/metrics` immediately using the built-in simulated worker:

```bash
git clone https://github.com/yankesswang/GPU-Control-Center.git
cd GPU-Control-Center
./scripts/demo.sh    # or: make demo
```

Open **`http://localhost:5180`**.

> **Honesty note**: Demo Mode sets `ENABLE_DEMO=true` and runs the `demo-agent` Compose profile. All simulated nodes, GPU metrics, and demo job executions are explicitly labeled **`simulated`** across the UI and API. Stop cleanly anytime with `./scripts/stop.sh`.

---

### Path 2: Standard Self-Hosted Setup (Real GPUs)

#### Requirements
- Docker & Docker Compose v2+
- Python 3.10+ & [uv](https://docs.astral.sh/uv/) (for the native host agent or `uvx` MCP bridge)
- At least one reachable **Ollama**, **LM Studio**, **ComfyUI**, **vLLM**, or **llama.cpp (`llama-server`)** instance (models remain managed by your runtimes)
- No host Node.js required (frontend builds inside Docker Node 22)

#### Option A — Build from Source (Recommended for development)

```bash
git clone https://github.com/yankesswang/GPU-Control-Center.git
cd GPU-Control-Center
./scripts/start.sh
```

#### Option B — Pre-built GHCR Images (Fastest pull-and-run)

```bash
git clone https://github.com/yankesswang/GPU-Control-Center.git
cd GPU-Control-Center
# First initialize .env secrets (chmod 600) or copy .env.example -> .env
docker compose -f compose.ghcr.yaml pull
docker compose -f compose.ghcr.yaml up -d
```

First startup automatically creates a `chmod 600` `.env` with random database and `AGENT_TOKEN` secrets, runs all Alembic migrations, and verifies container health.

| Service | Default URL | Notes |
| --- | --- | --- |
| **Web Console (GUI)** | `http://localhost:5180` | Bilingual (`EN` / `繁體中文`) 5-workspace control plane (Overview, Models, Jobs, Monitor, API & MCP) |
| **OpenAI & Native API** | `http://localhost:5180/v1` · `:5180/api/v1` | Same-origin Nginx proxy (direct API on `:8088`) |
| **Swagger / OpenAPI Docs** | `http://localhost:5180/docs` | Interactive API documentation |
| **MCP Endpoint** | `http://localhost:8090/mcp` or `:5180/mcp` | Streamable HTTP (`GET :8090/health`) |
| **Prometheus Metrics** | `http://localhost:8088/metrics` or `:5180/metrics` | Prometheus exposition format |
| **PostgreSQL** | `127.0.0.1:5440` | Credentials stored in local `.env` |

#### Install the Native Host Agent (Linux, macOS Apple Silicon, Windows)

Confirm your local runtime URLs (and optional cooperative VRAM handoff) in `.env`:

```dotenv
OLLAMA_URL=http://127.0.0.1:11434
LMSTUDIO_URL=http://127.0.0.1:1234
# LMSTUDIO_API_TOKEN=set-if-auth-enabled
COMFYUI_URL=http://127.0.0.1:8188
# Optional vLLM & llama.cpp (llama-server) runtimes
# VLLM_URL=http://127.0.0.1:8000
# VLLM_API_KEY=optional-vllm-api-key
# LLAMACPP_URL=http://127.0.0.1:8080
# LLAMACPP_API_KEY=optional-llamacpp-api-key
# Optional model directories for disk storage inventory & direct GGUF discovery
# LMSTUDIO_MODELS_DIR=/path/to/lmstudio/models
# COMFYUI_MODELS_DIR=~/ComfyUI/models
# Opt-in cooperative idle VRAM handoff (Ollama <-> ComfyUI)
# AUTO_VRAM_HANDOFF=false
```

Then install and start the native host agent for your OS (reads hardware telemetry and local runtimes directly without mounting the Docker socket):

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

#### Add Additional Compute Hosts
- **Hardware monitoring over SSH (SSH Key auto-connect)**: In **Overview**, select **Set Up Remote Connection** on the remote host. The central API manages a dedicated Ed25519 keypair in `/app/data/ssh/id_ed25519` (configurable via `GCC_SSH_PRIVATE_KEY_PATH`). Either use **First-time: Auto-Install Key** with a one-time remote password (never stored) to append the public key to `authorized_keys`, or copy the public key manually and choose **Key Installed: Connect Now**. The API verifies the host key against trusted OpenSSH known_hosts entries supplied in `GCC_SSH_KNOWN_HOSTS` (separate multiple entries with newlines), detects Linux, Windows or macOS, and automatically reconnects after disconnects or API restarts without a 1-hour expiry. Linux and macOS need Python 3, Windows uses PowerShell and CIM, and NVIDIA GPU sensors require `nvidia-smi`.
- **Zero-install LAN discovery (fastest)**: In the Web Console → **Compute Hosts → Add Host**, enter a name and IP (e.g., `10.8.22.92`). The backend probes ports `1234` (LM Studio), `11434` (Ollama), `8188` (ComfyUI), `8000` (vLLM), and `8080` (llama.cpp) in parallel and brings the host under central scheduling immediately.
- **Hybrid & Remote Native Host Agent (full GPU/unified-memory/power telemetry)**: Forward port `8088` over SSH (or Tailscale) and run the native agent on any Linux, macOS Apple Silicon (e.g., Mac Studio), or Windows RTX workstation:
  ```bash
  ssh -N -L 8088:127.0.0.1:8088 user@central-host
  ./scripts/connect-host.sh http://127.0.0.1:8088 gpu-worker-02
  ```

---

### Path 3: Connect Your Tools in 60 Seconds

Issue a scoped token in the Web Console under **API & MCP Hub** (`infer` role recommended), then paste one of the snippets below:

#### Claude Code (Streamable HTTP)

```bash
claude mcp add --transport http gpu-control-center \
  http://<host>:8090/mcp \
  --header "Authorization: Bearer gcc_mcp_YOUR_TOKEN"
```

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

#### Claude Desktop (`uvx` stdio bridge — no Docker on client)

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

#### OpenAI Python SDK (Text + Streaming + ComfyUI Images)

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:5180/v1", api_key="gcc_api_YOUR_TOKEN")

# Chat completion routed through the Fair-Share scheduler
reply = client.chat.completions.create(
    model="auto",
    messages=[{"role": "user", "content": "Explain Fair-Share GPU scheduling in 2 sentences."}],
    extra_headers={"X-GCC-SLA": "realtime"},
)
print(reply.choices[0].message.content)

# Image generation via ComfyUI
img = client.images.generate(
    model="comfyui:auto",
    prompt="isometric minimalist homelab server rack with glowing teal LEDs, studio lighting",
    size="1024x1024",
)
print(img.data[0].url)
```

---

## Observability & Security

### Prometheus `/metrics` & Grafana

Scrape live cluster, GPU, queue, scheduler, and power metrics from `GET /metrics`:

```yaml
# prometheus.yml
scrape_configs:
  - job_name: "gpu-control-center"
    metrics_path: /metrics
    scrape_interval: 15s
    # Optional: set METRICS_API_KEY in .env to require Bearer auth
    authorization:
      credentials: "your-metrics-api-key"
    static_configs:
      - targets: ["127.0.0.1:8088"]
```

### Optional Web Console Authentication

Web Console login is **off by default** for single-user local convenience. Before exposing port `5180` on a shared LAN or reverse proxy, enable built-in session auth in `.env` (uses **HMAC-signed `HttpOnly` cookies** and brute-force rate limiting):

```dotenv
WEB_AUTH_USERNAME=admin
WEB_AUTH_PASSWORD=change-me-to-a-strong-password
WEB_AUTH_TTL_SECONDS=43200
```

### LAN Exposure Checklist
- Issue at least one RBAC token in **API & MCP Hub** (or set `MCP_REQUIRE_AUTH=true`) before binding `API_BIND_HOST=0.0.0.0` or `MCP_BIND_HOST=0.0.0.0`.
- Configure `MCP_ALLOWED_HOSTS` when exposing MCP beyond loopback.
- Set `GCC_WEBHOOK_BLOCK_PRIVATE=true` on multi-tenant or internet-facing hosts to block private-IP SSRF in webhooks.
- See [SECURITY.md](SECURITY.md) for the complete threat model and responsible disclosure policy.

---

## Execution & Security Boundaries

We believe self-hosted infrastructure tools should be upfront about what they do — and don't do:

- **One managed slot per host**: The scheduler currently grants **1 active slot per compute host** to guarantee clean mutual exclusion around model load/unload and inference. We do **not** claim hard VRAM reservation or multi-slot GPU packing.
- **Opt-in Cooperative VRAM Handoff (`AUTO_VRAM_HANDOFF=true`)**: Disabled by default. When enabled, the host agent best-effort unloads idle Ollama models before running a ComfyUI job and frees idle ComfyUI VRAM cache before LLM inference. It **never** interrupts an active ComfyUI queue and is explicitly cooperative idle eviction — **not** hard VRAM reservation.
- **Runtime GPU targeting & server-managed endpoints**: **LM Studio** and **ComfyUI** support explicit per-GPU load targeting (`gpu_indices`). **Ollama** manages its own GPU allocation internally; **vLLM** and **llama.cpp (`llama-server`)** are server-managed (models stay loaded as configured by the server rather than loaded/unloaded dynamically via the UI).
- **Apple Silicon unified memory telemetry**: On macOS Apple Silicon hosts, the agent reports unified memory capacity/usage and GPU core count; temperature, wattage, and per-process utilization display `—` where macOS does not expose unprivileged sensors.
- **Unmanaged external traffic**: GPU Control Center only serializes requests sent through its central API or MCP endpoints. If an external app hits Ollama or ComfyUI directly, the dynamic scheduler detects GPU pressure and ComfyUI queue activity to back off, but will never forcibly kill unmanaged processes.
- **Host responsiveness guards**: The central scheduler defers new inference and model loads when RAM usage reaches 92%, available RAM falls below 4 GiB, Linux memory PSI `some avg10` reaches 20%, or any GPU reaches the hard thermal limit (88°C by default). These limits apply to every SLA, including realtime and `allow_defer=false`; model unloads remain permitted when the host slot is free. The Scheduler panel/API exposes RAM/PSI thresholds and a display-GPU protection toggle. PSI threshold 0 disables that check; RAM reserve 0 disables the absolute headroom check.
- **Per-card protection**: Cold model loads/inference defer when any GPU reaches `vram_guard_pct` (94% default), even when another GPU is idle. A warm-model hit can bypass only the cold-load VRAM check. Display-GPU protection additionally defers new work when a GPU reported as display-active reaches 90% utilization or the VRAM guard. An active external ComfyUI queue also defers new inference/loads. These are conservative host-wide admission checks, not GPU placement or VRAM reservations.
- **Automatic idle-model recovery**: With `auto_resource_recovery=true` (default), a resource-blocked request can trigger a central `scheduler-recovery` unload job after `recovery_idle_s` (30s default) without managed work. Recovery shares the host's single slot, selects an unused agent-owned llama-server model or idle ComfyUI cache, and checks runtime idleness again before release. Manually pinned models, the requested model, busy/pending ComfyUI queues, password-protected hosts, remote services and unsupported agents are excluded. It prefers another healthy host over eviction, releases one target at a time, enforces `recovery_cooldown_s` (60s default), and stops after three attempts per waiting request. A fresh heartbeat after recovery is required before inference resumes; success of an unload request alone does not bypass resource guards. Recovery jobs and reasons appear in Jobs and scheduler decisions; the Scheduler panel exposes the enable switch and timing controls.
- **Supported adjustments**: Automatic recovery clears idle ComfyUI cache and unloads agent-owned local llama-server instances whose `/slots` endpoint confirms no processing. Unknown/unsupported idle telemetry fails closed. External Ollama/LM Studio app/vLLM/llama.cpp services lack an exclusive idle/lifecycle contract and are not automatically unloaded. This does not move running models between GPUs, reduce an active request's context/batch, kill active processes, or enforce OS memory limits. Requests sent directly to runtime ports bypass central scheduling; all managed traffic should use the central API.
- **Recovery and telemetry limits**: Every heartbeat/claim re-evaluates current telemetry; jobs stay queued and become eligible after pressure clears, or route to another healthy compatible host. Host agents report available RAM (including reclaimable cache), swap and Linux PSI; unsupported metrics remain unknown, not zero. Older/service-only agents without these metrics retain compatibility and cannot provide the corresponding protection. Update the native host agent as well as the API/UI to enable the new measurements. Existing running jobs and unmanaged processes are never killed or throttled by these admission guards. They do not enforce OS RAM limits, change swap, repair driver/kernel faults, or guarantee that a newly admitted job will fit.

- **Disk & model file storage**: Clicking a host's **System Disk** opens total, used, and free capacity alongside model files sorted by occupied size (allocated disk blocks on Linux, file size on other platforms; filesystem-reserved space is noted separately, and shared Ollama blobs mean listed sizes are not guaranteed reclaimable space). Native agents scan `LMSTUDIO_MODELS_DIR` (falling back to LM Studio's `downloadsFolder`) and `COMFYUI_MODELS_DIR` (default `~/ComfyUI/models`) every minute and after deletions; remote hosts are scanned over an active SSH session (Python 3 on Linux/macOS, PowerShell on Windows). Unscanned roots and unreadable files are excluded from totals. Deleting a file requires explicit confirmation of the model name, path, and size; the host must be online, not in maintenance, unlocked, and have no pending jobs, and the target runtime must have all models unloaded with confirmed residency. Deletions run as centrally-queued jobs on the host's single slot and re-verify file identity (path, device, inode, size, mtime) immediately before `unlink` — unloading VRAM never deletes files on disk, and deleted files must be re-downloaded.
- **Ollama residency semantics**: Standard inference uses `keep_alive=0`; models loaded explicitly through GPU Control Center stay resident with `keep_alive=-1` until unloaded, and `/api/ps` is checked before releasing the host slot.
- **Simulated Demo Mode**: `ENABLE_DEMO=false` by default. Demo mode (`./scripts/demo.sh`) always marks simulated nodes, metrics, and job runs with `simulated: true`.
- **Safe shutdown on Linux hosts**: Always stop services with `./scripts/stop.sh` (`make down`; pass `--web-only` to stop only the web container for frontend rebuilds). `./scripts/start.sh` automatically calls `./scripts/stop.sh` before recreating running containers. On some Linux hosts Docker daemon signal permissions are restricted; **never restart a shared Docker daemon**.

---

## Testing, Benchmarks & Contributing

```bash
# Daily operations
./scripts/start.sh          # Build & start central services (+ native host agent if installed)
./scripts/demo.sh           # Launch zero-GPU simulated demo stack
./scripts/stop.sh           # Safely stop agent & containers while preserving PostgreSQL volumes
make logs                   # Tail container logs

# Automated test suites
make test                   # Isolated PostgreSQL unit & integration test suite
make test-mcp               # Live end-to-end MCP → Central API → Worker smoke test

# Multi-app contention benchmark (compares interactive SLA vs. background flood)
python3 scripts/benchmark_contention.py
```

Contributions are welcome! Please read **[CONTRIBUTING.md](CONTRIBUTING.md)** for architecture invariants and PR guidelines, and **[SECURITY.md](SECURITY.md)** for vulnerability reporting.

---

## Project Structure

```text
frontend/                          React + TypeScript + Vite 5-workspace bilingual Web Console + Nginx proxy (/api, /v1, /mcp, /metrics)
frontend/tests/                    Frontend unit tests (model categorization & operation error dismissals)
backend/app/main.py                FastAPI central API, queue state machine, storage/SSH/agent/metrics/auth endpoints
backend/app/external_api.py        OpenAI-compatible (/v1/*) and Native REST (/api/v1/*) gateway with dynamic model resolution
backend/app/scheduler.py           Dynamic Fair-Share scheduler (SLA, aging, SJF, Peak-EWMA TTFT, KV-cache affinity, circuit breaker, guards, dry-run)
backend/app/resource_recovery.py   Fail-closed bounded automatic idle-model & ComfyUI cache recovery
backend/app/mcp_server.py          MCP Server (17 Tools, 3 Resources, 2 Prompts, RBAC auth middleware)
backend/app/mcp_auth.py            Scoped API/MCP token issuance, SHA-256 verification, tool catalog
backend/app/agent.py               Cross-platform native host telemetry (Linux/macOS/Windows), model discovery & lease loop
backend/app/local_runtime.py       Direct GGUF / ComfyUI disk discovery & agent-managed llama-server execution
backend/app/runtimes.py            Ollama streaming inference, model control, and residency verification
backend/app/services.py            LM Studio inference/model control & ComfyUI execution/cache control
backend/app/openai_runtimes.py     vLLM & llama.cpp (llama-server) OpenAI-compatible runtime adapters
backend/app/platform_telemetry.py  Cross-platform GPU, host RAM/PSI, disk & Apple Silicon unified memory telemetry
backend/app/ssh_telemetry.py       Persistent Ed25519 SSH key auto-connect remote telemetry (Linux/macOS/Windows)
backend/app/ssh_probe.py           Lightweight cross-platform SSH metric & GPU probe scripts
backend/app/model_storage.py       Local & SSH disk usage / model file inventory & identity-verified deletion (+ Windows PS1 helper)
backend/app/vram_handoff.py        Opt-in cooperative idle VRAM handoff (Ollama <-> ComfyUI)
backend/app/artifacts.py           Generated image artifact storage & authenticated download serving
backend/app/webhooks.py            Async job webhooks with HMAC-SHA256 signing & optional SSRF guard
backend/app/placement.py           NVIDIA per-GPU process VRAM observation & model placement normalization
backend/app/energy.py              GPU power sampling, TOU tariff billing, 7x24 heatmaps & reconciliation
backend/app/hardware_history.py    Long-term GPU/host telemetry history, anomaly alerts & ops logs
backend/app/host_auth.py           Per-host operation password (scrypt + signed cookies + rate limiting)
backend/app/web_auth.py            Optional HMAC-signed HttpOnly Web Console authentication
backend/app/metrics.py             Prometheus /metrics exposition collector
backend/app/connections.py         Zero-install LAN host discovery & remote runtime supervision
backend/app/remote_connections.py  Persisted remote connection management & auto-reconnection
backend/migrations/                Alembic PostgreSQL migrations (0001–0021)
backend/tests/                     Isolated PostgreSQL integration tests & live MCP smoke test
mcp-package/                       Standalone stdio↔HTTP MCP bridge CLI (`gpu-control-center-mcp` for `uvx`)
integrations/comfyui/              Optional ComfyUI internal VRAM & loaded-model telemetry extension
scripts/                           Start/stop/demo, Linux/macOS/Windows host agent installers, contention benchmark
docs/                              External API & MCP guides (English & Traditional Chinese)
compose.yaml / compose.ghcr.yaml   Local-build and pre-built GHCR Docker Compose definitions
```

---

## License

Released under the **[MIT License](LICENSE)** — Copyright © 2026 yankesswang.
