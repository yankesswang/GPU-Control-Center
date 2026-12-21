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

[Quick Start](#quick-start) · [Examples](#use-it-your-way) · [Features](#key-features) · [Scheduling](#how-dynamic-scheduling-works) · [Benchmark](#reproducible-contention-benchmark) · [Compare](#how-it-compares) · [API Docs](docs/external-api.en.md) · [MCP Guide](docs/mcp.en.md)

</div>

---

<p align="center">
  <img src="docs/assets/demo.gif" alt="GPU Control Center — Interactive Walkthrough" width="100%" />
</p>

<details>
<summary><strong>📸 Visual Tour — View all 6 high-res screenshots (5 Workspaces)</strong></summary>
<br />
<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/overview-dashboard.png" alt="Overview Dashboard — Live Multi-GPU Telemetry & Active Workloads" width="100%" />
      <p align="center"><sub><strong>1. Overview</strong> — Live multi-GPU load, wattage, VRAM, active workloads & disk</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/models-workspace.png" alt="Models Workspace — Multi-Runtime Catalog, Categories & VRAM Fit" width="100%" />
      <p align="center"><sub><strong>2. Models</strong> — Unified LM Studio, Ollama & ComfyUI catalog with drag-to-GPU & VRAM fit</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/jobs-scheduler.png" alt="Jobs & Dynamic Fair-Share Scheduler Policy" width="100%" />
      <p align="center"><sub><strong>3. Jobs & Scheduler</strong> — Dispatch Floor, 7 policies, SLA tiers & Fair-Share pressure</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/scheduler-and-energy.png" alt="Electricity Cost & Local vs Cloud API Savings ROI" width="100%" />
      <p align="center"><sub><strong>4. Energy & Cloud ROI</strong> — Real TOU power bills & Local vs. Cloud API savings</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/hardware-history.png" alt="Hardware History — Thermal Curves, VRAM & Anomaly Alerts" width="100%" />
      <p align="center"><sub><strong>5. Hardware History</strong> — Thermal, load & VRAM timelines with warn/critical guardrails</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/mcp-and-api-hub.png" alt="API & MCP Hub — Scoped RBAC Tokens & Client Snippets" width="100%" />
      <p align="center"><sub><strong>6. API & MCP Hub</strong> — 20+ API endpoints, 23 MCP tools, RBAC tokens & SDK snippets</sub></p>
    </td>
  </tr>
</table>
</details>

---

## Why GPU Control Center?

Running **Ollama**, **LM Studio**, **ComfyUI**, **vLLM**, and **llama.cpp** across 1–3+ local machines works great — until Claude Code, Cursor, chatbots, and overnight ComfyUI batches hit them at the same time.

| Without GPU Control Center | With GPU Control Center |
| :--- | :--- |
| Local GPU hits 95% VRAM or runs ComfyUI → new requests stall or OOM | **Dynamic scoring automatically overflows jobs to idle remote GPUs** or healthy fallbacks |
| Batch image workflows starve interactive chats and coding agents | **PostgreSQL Fair-Share SLA queue** + opt-in **Cooperative VRAM Handoff** keeps interactive work fast |
| Hardcoding `:11434`, `:1234`, `:8188`, `:8000`, `:8080` per host | **One `/v1` OpenAI + `/v1/messages` Anthropic + `/mcp` gateway** with `model: "auto"` & KV-cache affinity |
| Migrating weights or mounting Docker socket as root | **Keep your existing runtimes & model folders** — native agent (Linux / macOS / Windows) or agentless SSH |
| Guessing why jobs wait or what GPUs add to your power bill | **Explainable routing** (`/explain`, Dry-Run), **TOU power-bill & Cloud ROI**, and **Grafana** dashboard |

---

## Quick Start

Requires Docker Compose v2+ and Python 3.10+ (no host Node.js required).

```bash
git clone https://github.com/yankesswang/GPU-Control-Center.git
cd GPU-Control-Center

# Option 1 — Try in 30s (No GPU required, simulated worker)
./scripts/demo.sh

# Option 2 — Self-hosted on real GPUs (build from source)
./scripts/start.sh

# Option 3 — Pre-built GHCR images (fastest pull-and-run)
python3 scripts/ensure_env.py && docker compose -f compose.ghcr.yaml pull && docker compose -f compose.ghcr.yaml up -d
```

Open **`http://localhost:5180`** (bilingual `EN` / `繁體中文` console; API at `:5180/v1`, Swagger at `:5180/docs`, MCP at `:8090/mcp`, Prometheus at `:8088/metrics`). Stop cleanly with `./scripts/stop.sh`.

### Connect Your GPUs (Linux / macOS Apple Silicon / Windows)

Confirm runtime URLs in `.env` (`OLLAMA_URL`, `LMSTUDIO_URL`, `COMFYUI_URL`, optional `VLLM_URL`, `LLAMACPP_URL`), then install the native agent (no Docker socket required):

```bash
./scripts/install-host-agent.sh        # Linux (NVIDIA + systemd --user)
./scripts/install-host-agent-macos.sh  # macOS Apple Silicon (LaunchAgent + unified memory)
```
```powershell
.\scripts\install-host-agent-windows.ps1  # Windows (PowerShell + Scheduled Task + NVIDIA)
```

- **Add more hosts**: Use **LAN auto-discovery** (Overview → Add Host), **agentless SSH** (Overview → Add Device / Ed25519 keypair to monitor Linux/macOS/Windows and start registered services without installing an agent), or a **tunneled native agent** (`./scripts/connect-host.sh http://127.0.0.1:8088 gpu-worker-02`).

<details>
<summary><strong>Copy-paste configs: Cursor / Windsurf, Claude Desktop (uvx), Prometheus & Optional Web Auth</strong></summary>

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
    authorization:
      credentials: "your-metrics-api-key" # Optional: set METRICS_API_KEY in .env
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

## Use It Your Way

### 1. Point Claude Code at Your Local GPU Fleet (`/v1/messages`)
```bash
# Unknown claude-* aliases automatically resolve to your best local LLM
ANTHROPIC_BASE_URL=http://localhost:5180 ANTHROPIC_API_KEY=gcc_api_YOUR_TOKEN claude
```

### 2. Connect AI Agents via MCP (23 RBAC Tools), Agent Skill & `gpucc` CLI
```bash
# Add Streamable HTTP MCP server to Claude Code
claude mcp add --transport http gpu-control-center http://<host>:8090/mcp \
  --header "Authorization: Bearer gcc_mcp_YOUR_TOKEN"

# Or use the zero-install gpucc CLI from any terminal / cron script
alias gpucc='uvx --from "git+https://github.com/yankesswang/GPU-Control-Center.git#subdirectory=mcp-package" gpucc'
cat error.log | gpucc ask "Explain the root cause in 3 bullets" --no-think
gpucc image "isometric homelab server rack, glowing emerald LEDs" -o rack.png
gpucc energy --range 7d
```

- Includes a built-in **Agent Skill** ([`skills/gpu-control-center/SKILL.md`](skills/gpu-control-center/SKILL.md)) that teaches coding agents to respect the central queue, avoid `max_tokens` exhaustion on thinking models, reuse `session_id` for KV-cache hits, and ask before unloading someone else's model.

<details>
<summary><strong>Full 23 MCP Tools & <code>gpucc</code> CLI Reference</strong></summary>

| Task | MCP Tools (`read` / `infer` / `admin`) | `gpucc` CLI |
| :--- | :--- | :--- |
| **Inspect fleet** | `list_nodes`, `list_models` (`read`) | `gpucc nodes`, `gpucc models --llm` |
| **Run local LLM** | `run_inference`, `chat` (`infer`) | `cat err.log \| gpucc ask "root cause?" --no-think` |
| **ComfyUI images** | `generate_image` → `get_artifact` (`infer` / `read`) | `gpucc image "homelab rack" -o out.png` |
| **Queue control** | `submit_job`, `wait_for_job`, `cancel_job`, `retry_job` | `gpucc jobs`, `gpucc wait <id>`, `gpucc cancel <id>` |
| **Explain & dry-run** | `explain_wait`, `simulate_dispatch`, `get_scheduler_state` | `gpucc explain <id>` |
| **Energy & alerts** | `get_energy_analytics`, `get_hardware_events`, `get_hardware_analytics` | `gpucc energy --range 7d`, `gpucc hw events` |
| **Fleet admin** | `manage_model`, `set_default_runtime`, `set_node_maintenance` (`admin`) | `gpucc call manage_model ...` |

</details>

### 3. Drop-In OpenAI SDK (Chat + Tools + Embeddings + ComfyUI Images)
```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:5180/v1", api_key="gcc_api_YOUR_TOKEN")

reply = client.chat.completions.create(
    model="auto",  # Also supports auto:coding, auto:reasoning, auto:vision, auto:fast
    messages=[{"role": "user", "content": "Explain Fair-Share GPU scheduling in 2 sentences."}],
    extra_headers={"X-GCC-SLA": "realtime", "X-GCC-Session-ID": "sess-demo"},
)
vec = client.embeddings.create(model="auto", input="local RAG chunk")
img = client.images.generate(model="comfyui:auto", prompt="minimalist dark workstation", size="1024x1024")
```

---

## Key Features

- **Unified AI Gateway**: OpenAI (`/v1/chat/completions`, `/v1/embeddings`, `/v1/images/generations`), Anthropic (`/v1/messages` + `thinking` + `tool_use`), native async REST (`/api/v1/*`, SSE, `Idempotency-Key`, HMAC-SHA256 webhooks), and a lightweight Python SDK ([`client-package/`](client-package/)).
- **Agent-Native MCP Hub**: 23 RBAC-scoped tools (`read` / `infer` / `admin`), 3 resources, 2 prompts, `uvx` stdio bridge, `gpucc` CLI, and built-in Agent Skill.
- **Dynamic Fair-Share Scheduler**: 5 SLA classes + priority bands, Fair-Share weights, Peak-EWMA latency/throughput learning, KV-cache session affinity, per-model circuit breakers, load failover, host/disk/thermal admission guards, and `/explain` Dry-Run simulations.
- **Live 2D/3D Dispatch Floor & Policy Console**: Visualize real-time fleet routing, inspect dispatch logs, and tune 7 scheduling presets with plain-language goals.
- **Multi-Runtime GPU Workbench**: Keep existing Ollama, LM Studio (plus direct `llama-server` replicas with measured VRAM tracking & optional MTP decoding), ComfyUI, vLLM, and llama.cpp — with per-GPU **"Reserve for me"**, drag-to-GPU load, manual unload anywhere, Cooperative VRAM Handoff, safe disk cleanup, and per-host `scrypt` passwords.
- **Electricity Billing, Cloud ROI & Observability**: Flat / Progressive / 2–3 tier TOU tariffs (`TW / US / EU / UK / JP / CN`), Local Electricity vs. Cloud API Savings ROI, GPU/CPU thermal & sensor history, system alerts + Ops Log, and Prometheus `/metrics` + Grafana JSON.

---

## How Dynamic Scheduling Works

Every queued job is continuously scored against live telemetry — **not** static round-robin. See the full specification in [`docs/scheduler-algorithm.md`](docs/scheduler-algorithm.md).

| Real-World Scenario | What the Scheduler Does Automatically |
| :--- | :--- |
| **Local RTX GPU is full (≥94% VRAM) or running ComfyUI** | Immediately overflows new LLM requests to an idle remote host without stalling or evicting local weights. |
| **Multi-turn chat (`X-GCC-Session-ID`) or shared RAG prompt** | Boosts KV-cache prefix & session locality so follow-up turns stick to the warm host. |
| **A runtime or model crashes 3 times in a row** | Opens a **per-model circuit breaker** (60s cooldown → half-open probe) and routes to healthy fallbacks. |
| **Nightly batch flood hits while Claude Code is active** | SLA + Fair-Share prioritizes `realtime`/`interactive` work while aging ensures batch jobs never starve. |

<details>
<summary><strong>3-Stage Dispatch Pipeline (Admission Guards → Multi-Factor Scoring → Cross-Host Overflow)</strong></summary>

```text
Incoming Request (/v1, /v1/messages, /api/v1, /mcp)
  ├─ Stage 1 · Admission Guards: PG slot lock (SKIP LOCKED), RAM / Linux PSI, per-card VRAM,
  │            GPU thermal hard limit, disk guard, circuit breakers & peak-tariff deferral.
  ├─ Stage 2 · Dynamic Scoring:  Task Urgency (SLA, priority bands, aging, EDF deadline, Fair-Share, SJF)
  │            + Node Fit (warm hit, VRAM fit, KV-cache locality, Peak-EWMA TTFT & tok/s, idleness, thermals).
  └─ Stage 3 · Overflow & Failover: Auto-overflows to idle remote hosts, yields to materially better hosts
               within `route_reservation_s`, and fails over across `fallback_models` — all inspectable via `/explain`.
```

</details>

---

## Reproducible Contention Benchmark

Measured via `python3 scripts/benchmark_contention.py` against a single-slot **Simulated Demo Mode** worker (`model: demo.progress`, `balanced` policy, 13 concurrent mixed-SLA jobs — *explicitly simulated, not real GPU inference*):

| App Source | SLA Class | Priority | Submitted | Completed | Failed | Queue Wait p50 | Queue Wait p95 | E2E p50 | E2E p95 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `app-chat` | `realtime` | 9 | 3 | 3 | 0 | **3.72 s** | **3.75 s** | 7.77 s | 7.79 s |
| `app-image` | `interactive` | 5 | 4 | 4 | 0 | **3.82 s** | **4.53 s** | 7.86 s | 8.57 s |
| `app-nightly` | `batch` | 1 | 6 | 6 | 0 | 39.15 s | 48.24 s | 43.19 s | 52.28 s |

> Realtime/interactive jobs waited **10.5× less** (p50) than batch flood traffic with zero failures. Reproduce in 60s: `./scripts/demo.sh && python3 scripts/benchmark_contention.py` (or pass `--model ollama:<your-model>`).

---

## How It Compares

| Capability | **GPU Control Center** | llama-swap | LiteLLM | GPUStack | gpuq |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Keep existing Ollama / LM Studio / ComfyUI / vLLM installs | ✅ | ✅ | ⚠️ *(proxy)* | ❌ *(managed)* | ✅ |
| Multi-host & cross-OS (Linux + macOS + Windows) | ✅ | ❌ | ❌ | ✅ | ❌ *(Linux)* |
| OpenAI `/v1` + Anthropic `/v1/messages` + ComfyUI API | ✅ | ⚠️ *(OpenAI)* | ⚠️ *(LLM only)* | ⚠️ *(OpenAI)* | ❌ |
| Dynamic Fair-Share queue, SLA, KV-cache & auto-overflow | ✅ *(1 slot/host)* | ❌ | ⚠️ *(rate limits)* | ✅ | ⚠️ *(per-GPU lease)* |
| Built-in RBAC MCP Server (23 tools) + `gpucc` CLI + Skill | ✅ | ❌ | ⚠️ *(MCP gateway)* | ❌ | ❌ |
| Explainable routing (`/explain` & Dry-Run simulator) | ✅ | ❌ | ❌ | ❌ | ❌ |
| Real TOU electricity bills, Cloud ROI & Grafana JSON | ✅ | ❌ | ⚠️ *(API spend)* | ⚠️ *(metrics)* | ❌ |
| Per-GPU multi-slot VRAM packing / hard reservation | ❌ *(1 slot/host)* | ❌ | ❌ | ✅ | ✅ |

> **Best fit**: You already run Ollama, LM Studio, ComfyUI, vLLM, or llama.cpp across 1–3+ machines and want one smart gateway, Fair-Share queue, and power-cost dashboard without migrating models into a heavy orchestrator.

---

## Honest Execution & Security Boundaries

- **One managed slot per host**: Grants 1 active slot per compute host for clean mutual exclusion; does **not** claim hard VRAM reservation or multi-slot packing.
- **Cooperative VRAM Handoff (`AUTO_VRAM_HANDOFF=true`)**: Opt-in best-effort idle eviction between Ollama and ComfyUI; never interrupts an active ComfyUI queue.
- **Host guards & bounded idle recovery**: Admission guards and fail-closed idle recovery protect host stability without killing running jobs or external processes.
- **Cloud Savings ROI is an estimate**: Compares recorded local tokens/images against editable USD reference API rates (excluding maintenance and simulated runs by default).
- **Simulated Demo Mode**: Always explicitly marked `simulated: true`.
- **Safe Linux shutdown**: Always stop with `./scripts/stop.sh` (`make down`); never restart a shared Docker daemon.

Full details: **[Execution & Security Boundaries](docs/architecture-boundaries.md)** · **[SECURITY.md](SECURITY.md)** · **[External API Guide](docs/external-api.en.md)** · **[MCP Guide](docs/mcp.en.md)**.

---

## Development & Project Structure

```bash
./scripts/start.sh                      # Start central services (+ native host agent if installed)
./scripts/stop.sh                       # Safely stop services while preserving PostgreSQL volumes
make test                               # Isolated PostgreSQL unit & integration tests
make test-mcp                           # Live MCP -> Central API -> Worker smoke test
```

<details>
<summary><strong>System Architecture Diagram</strong></summary>

```text
Apps & Agents (/v1, /v1/messages, /api/v1) ──┐                      ┌── Prometheus / Grafana (/metrics)
AI Agents & CLI (MCP 23 Tools, gpucc, Skill) ┼─▶ FastAPI API (:8088)◀┼── MCP Server (:8090/mcp)
React + TS Bilingual Console (Nginx :5180) ──┘         │            └── Web Auth + RBAC Tokens (SHA-256)
                                                       ▼
                                          PostgreSQL 17 (:5440, Alembic 0001–0034)
                                                       │ Heartbeat / Claim / Report
                                       ┌───────────────┴───────────────┐
                                       ▼                               ▼
                      Cross-Platform Native Agent             Remote / LAN Hosts
                      (Linux · macOS · Windows)               (LAN Discovery · Agentless SSH)
```

</details>

<details>
<summary><strong>Repository Layout</strong></summary>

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
docs/                              External API, MCP, Scheduler Algorithm, and Execution Boundary guides (EN & 繁體中文)
```

</details>

Contributions are welcome — see **[CONTRIBUTING.md](CONTRIBUTING.md)**. Released under the **[MIT License](LICENSE)** © 2026 yankesswang.
