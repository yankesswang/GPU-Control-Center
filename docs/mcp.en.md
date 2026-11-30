# MCP Integration Guide

**English** | [繁體中文](mcp.md)

GPU Control Center ships a first-class **Model Context Protocol (MCP)** server so any external agent or IDE — **Claude Code**, **Claude Desktop**, **Cursor**, **Windsurf**, **Codex CLI**, OpenAI Agents SDK, LangChain / LangGraph, n8n, Dify, or custom Python agents — can inspect your local GPUs, run inference, check queue fairness, and manage models safely through the central scheduler.

Every MCP tool call routes through the central FastAPI API and PostgreSQL job queue — there is no parallel queue, and every agent-submitted job is visible in real time inside the Web Console.

---

## 1. Transports & Endpoints

| Transport | Endpoint / Command | Best For |
| --- | --- | --- |
| **Streamable HTTP (Recommended)** | `http://<host>:8090/mcp` or same-origin proxy `http://<host>:5180/mcp` | Claude Code, Codex CLI, Cursor, Windsurf, Python MCP SDK, LangChain, remote LAN agents |
| **Standalone stdio Bridge (`uvx`)** | `uvx --from .../mcp-package gpu-control-center-mcp` | Claude Desktop and stdio-only MCP clients (zero Docker install on client machine) |
| **Legacy SSE** | `python -m app.mcp_server --transport sse` (`/sse`) | Older SSE-only MCP clients |
| **Health Check** | `GET http://<host>:8090/health` | Reverse proxies and readiness probes |

---

## 2. Authentication & RBAC

Issue a dedicated API token for each agent in the Web Console under **API & MCP Hub** (`http://localhost:5180`):

- Plaintext tokens (`gcc_mcp_...`) are shown **once** at creation time; PostgreSQL stores only their **SHA-256 hash**.
- Each token binds a **`source_tag`** (automatically attached to every job for Fair-Share scheduling and audit logs) and an **RBAC role**, tracking request counts and last-used timestamps with one-click revocation.

| Role | Permitted Operations | Recommended For |
| --- | --- | --- |
| `read` | Inspect nodes/GPUs/VRAM/thermals, list models/jobs, explain queue wait, inspect scheduler & energy analytics, read MCP Resources | Monitoring bots, dashboards, read-only assistants |
| `infer` | Everything in `read` + synchronous inference (`run_inference`), async job submission (`submit_job`), cancel, and retry | **Most coding & AI agents (recommended default)** |
| `admin` | Everything in `infer` + model load/unload (including per-GPU `gpu_indices`), default runtime switching, and node maintenance mode | Ops and automation agents |

> **Auto-Enforced Security**: In a fresh local install with no issued tokens (and no `MCP_API_KEY` / `MCP_REQUIRE_AUTH=true`), loopback MCP requests are open for fast testing. Once you issue your first token, `Authorization: Bearer <token>` (or `X-API-Key: <token>`) is automatically enforced on every HTTP MCP request.
> If a compute host also has a **per-host operation password** configured, even an `admin` token must supply `host_password` to `manage_model` — host passwords are never bypassed.

---

## 3. LAN & Remote Exposure

By default, `compose.yaml` binds MCP to `127.0.0.1:8090`. To allow agents on other LAN machines to connect, issue at least one token first, then update `.env` and restart with `./scripts/start.sh`:

```dotenv
# Listen on all interfaces (or a specific LAN IP)
MCP_BIND_HOST=0.0.0.0
MCP_PORT=8090

# Host header allowlist: list specific hosts or use * behind a LAN/reverse proxy
MCP_ALLOWED_HOSTS=192.168.1.50:*,gpu.lab.internal:*
# Optional: set MCP_ALLOWED_ORIGINS for browser / cross-origin proxies

# Optional: enforce auth immediately at startup even before GUI tokens exist
MCP_REQUIRE_AUTH=true
```

For exposure beyond a trusted LAN, always place an HTTPS reverse proxy (Nginx, Caddy, Cloudflare Tunnel, or Tailscale Serve) in front of `http://127.0.0.1:8090/mcp` or `http://127.0.0.1:5180/mcp`, and issue per-client `infer` or `read` tokens.

---

## 4. Client Configuration Snippets

The Web Console's **API & MCP Hub** page generates copy-paste configs pre-filled with your endpoint and newly issued token. Standard formats are shown below:

### Claude Code (Streamable HTTP)

```bash
claude mcp add --transport http gpu-control-center \
  http://<host>:8090/mcp \
  --header "Authorization: Bearer gcc_mcp_YOUR_TOKEN"
```

### Codex CLI

```bash
export GPU_MCP_TOKEN="gcc_mcp_YOUR_TOKEN"
codex mcp add gpu-control-center \
  --url http://<host>:8090/mcp \
  --bearer-token-env-var GPU_MCP_TOKEN
```

### Cursor / Windsurf / Generic Streamable HTTP Client

```json
{
  "mcpServers": {
    "gpu-control-center": {
      "url": "http://<host>:8090/mcp",
      "headers": {
        "Authorization": "Bearer gcc_mcp_YOUR_TOKEN"
      }
    }
  }
}
```

### Claude Desktop & stdio-Only Clients (`uvx` Bridge)

No Docker or full repository checkout is required on the client machine — run the standalone `gpu-control-center-mcp` stdio bridge from [`mcp-package/`](../mcp-package/) directly with `uvx`:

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

For local development, point `--from` to your local checkout: `--from /path/to/GPU-Control-Center/mcp-package`.

### Python Agent (Official MCP SDK / LangChain / OpenAI Agents)

```python
import asyncio
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

async def main():
    url = "http://<host>:8090/mcp"
    headers = {"Authorization": "Bearer gcc_mcp_YOUR_TOKEN"}
    async with streamablehttp_client(url, headers=headers) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            # One-call synchronous inference (omitting model auto-picks an available LLM)
            res = await session.call_tool("run_inference", {
                "prompt": "Summarize the benefits of centralized local GPU scheduling in 3 bullets.",
                "max_tokens": 256,
            })
            print(res.structuredContent["text"])

asyncio.run(main())
```

---

## 5. Catalog of Tools, Resources & Prompts

### Tools (23)

| Tool | Role | Description |
| --- | --- | --- |
| `list_resources` | `read` | Full cluster snapshot including nodes, models, and summary (backward-compatible) |
| `list_nodes` | `read` | Compact list of hosts with GPU VRAM, utilization, temperature, power draw, loaded models, and current slot holder |
| `list_models` | `read` | Filter discovered models by runtime (`ollama` / `lmstudio` / `comfyui`), availability, and modality |
| `run_inference` | `infer` | **Primary inference tool**: submits a job, waits server-side for completion, and returns generated text + tokens/s (auto-selects a model if omitted) |
| `chat` | `infer` | Multi-turn chat: pass the full `messages` history (`system`/`user`/`assistant`), wait server-side, and get the assistant reply; reuse `session_id` across turns for KV-cache affinity |
| `generate_image` | `infer` | ComfyUI image generation through the central scheduler (prompt, size, steps, cfg, seed, LoRA); waits and returns `artifact_id`s |
| `get_artifact` | `read` | Returns a generated image inline as MCP image content (plus metadata) so the agent can see it |
| `submit_job` | `infer` | Submits an async job and returns `job_id` immediately (supports SLA tier, deadline, and fallback models) |
| `wait_for_job` | `read` | Waits server-side until a job reaches a terminal state while emitting MCP progress notifications |
| `list_jobs` | `read` | Lists recent jobs filtered by `status` and `source` |
| `get_job` | `read` | Fetches full status, partial output, event timeline, and result for a single job |
| `explain_wait` | `read` | Explains queue rank, eligible hosts, current slot holder, and blocking reason (without fabricating fake ETAs) |
| `cancel_job` | `infer` | Cancels a queued job or requests a safe-boundary cancel on a running job |
| `retry_job` | `infer` | Retries a failed or cancelled job with its original prompt and parameters |
| `get_energy_analytics` | `read` | Live GPU power draw, kWh usage, TOU electricity cost estimates, CO₂, and per-GPU / per-model attribution |
| `get_hardware_events` | `read` | Hardware alerts (GPU over-temperature, VRAM pressure, host offline) filtered by severity, host, or unacknowledged state |
| `get_hardware_analytics` | `read` | GPU temperature / utilization / VRAM history summary, fleet health score, per-GPU / per-host profiles and insights (raw series via `include_timeseries`) |
| `get_scheduler_state` | `read` | Current scheduler policy, host health & warm models, Fair-Share pressure, dispatch plan, and decision log |
| `simulate_dispatch` | `read` | Dry-run dispatch simulation against live cluster state showing host selection and score breakdown without enqueueing |
| `manage_model` | `admin` | Load or unload a model on a specific host (supports LM Studio / ComfyUI `gpu_indices`, `replace`, and `host_password`) |
| `set_default_runtime` | `admin` | Switch a host's preferred runtime (`lmstudio` or `ollama`) |
| `set_node_maintenance` | `admin` | Enable or disable maintenance mode on a host |
| `acknowledge_hardware_events` | `admin` | Acknowledge specific hardware alerts by id, or all open alerts (optionally scoped to one host) |

### Resources (3)

- `gpu://overview` — Cluster overview JSON snapshot
- `gpu://nodes` — Compact JSON snapshot of all compute hosts and GPUs
- `gpu://models` — Available model catalog JSON snapshot

### Prompts (2)

- `cluster_health_check` — Guides an agent to inspect cluster hardware, queue bottlenecks, uncertain/stuck jobs, and power draw
- `run_local_llm` — Guides an agent to pick an available local model and run a requested task

---

## 6. Verification

```bash
make test       # Isolated PostgreSQL unit & integration tests (tokens, RBAC, all 23 tools)
make test-mcp   # Live end-to-end MCP → Central API → Worker protocol smoke test
```

If authentication is enabled, pass a valid token when running the smoke test:

```bash
docker compose exec -T -e MCP_API_KEY=<your-token> mcp python tests/smoke_mcp.py
```
