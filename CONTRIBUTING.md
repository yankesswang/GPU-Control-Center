# Contributing to GPU Control Center

Thank you for your interest in contributing to **GPU Control Center**! Whether you are fixing a bug, adding runtime support, improving scheduler policies, or refining documentation, we welcome your pull requests and issues.

---

## Architectural Invariants

Before writing code, please keep these core invariants in mind — every PR is reviewed against them:

1. **Single Central Queue & State Machine**: Queue ownership, job leases, and task state transitions live exclusively in the FastAPI central API backed by PostgreSQL. The Web Console, OpenAI-compatible `/v1` gateway, Native REST `/api/v1`, MCP server, and Host Agent all call the central API. Never introduce parallel queues or divergent job state in a client or adapter.
2. **Honest Capabilities & Boundaries**:
   - The scheduler currently grants **1 managed slot per host** (`one slot per host`) to guarantee mutual exclusion around model load/unload and inference. Do not claim hard VRAM reservation or multi-slot GPU packing unless that mechanism is truly implemented and verified.
   - Demo mode (`ENABLE_DEMO=true` / `./scripts/demo.sh`) metrics and execution must always remain explicitly labeled `simulated`.
   - LM Studio and ComfyUI support per-GPU load targeting (`gpu_indices`); Ollama controls its own GPU allocation.
3. **Alembic Migrations Only**: Any database schema change must ship with an Alembic migration under `backend/migrations/versions/` that preserves existing PostgreSQL volumes cleanly. Never mutate schema out-of-band.
4. **No Committed Secrets or Generated Data**: Never commit `.env`, `.env.agent`, API/MCP tokens, generated artifacts, or local database data.
5. **Safe Container Shutdown on Linux Hosts**: Use `./scripts/stop.sh` (`make down`) to stop the stack cleanly. On some Linux setups Docker daemon signal permissions are restricted; never instruct users or scripts to restart a shared Docker daemon.

---

## Development Workflow

### Prerequisites

- Docker & Docker Compose v2+
- Python 3.10+ (for local agent / `mcp-package` work)
- Node.js 22+ (optional for local frontend dev; Docker builds the frontend automatically)

### 1. Start the Local Stack

```bash
# Standard stack (builds local images, auto-generates .env on first run, runs migrations)
./scripts/start.sh

# Or try Demo Mode without an NVIDIA GPU (simulated telemetry & worker)
./scripts/demo.sh
```

### 2. Run Backend Integration & Unit Tests

Tests run against an isolated PostgreSQL schema inside the `api` container:

```bash
make test
```

If running locally outside Docker (matching CI):

```bash
cd backend
alembic upgrade head
pytest -q
ruff check .   # lint: syntax, pyflakes, bugbear (config: backend/ruff.toml)
mypy           # gradually typed modules listed in backend/mypy.ini
```

New backend modules should be added to `files` in `backend/mypy.ini` once they type-check.

### 3. Run the Live MCP Protocol Smoke Test

Verifies end-to-end MCP → Central API → Worker job flow:

```bash
make test-mcp
```

> If you have issued MCP tokens or enabled auth, pass a valid token:
> `docker compose exec -T -e MCP_API_KEY=<your-token> mcp python tests/smoke_mcp.py`

### 4. Build & Type-Check the Frontend

```bash
cd frontend
npm ci
npm test        # node:test unit tests in frontend/tests (Node 22+)
npm run build   # tsc type-check + production bundle
```

### API Error Contract

Every error response is `{"detail": "<English message>", "code": "<snake_case_code>"}`.
Raise `ApiError(status, code, message)` from `backend/app/errors.py` for errors a user or client can act on;
plain `HTTPException` still works and gets a status-derived code (`not_found`, `conflict`, ...).
Request validation errors keep pydantic's error list in `detail` with `code: "validation_error"`.
Write messages in English and add the Traditional Chinese text for new codes to
`API_ERROR_ZH` in `frontend/src/apiErrorText.ts`; the console translates by `code`.

### 5. Create a Database Migration

```bash
docker compose exec api alembic revision -m "short_description"
# Edit the generated file in backend/migrations/versions/
docker compose exec api alembic upgrade head
```

### 6. Stop the Stack Safely

```bash
./scripts/stop.sh
```

---

## Project Layout

- `backend/app/` — FastAPI central API, dynamic scheduler, OpenAI/REST external API, MCP server, host agent, runtimes (Ollama / LM Studio / ComfyUI), energy accounting, hardware history, webhooks, Prometheus `/metrics`, and optional Web Console auth.
  - `main.py` assembles the app (middleware, error handlers, routers) and runs background tasks (lease reconciliation, SSH auto-connect, retention).
  - `routers/` — console and agent HTTP routes, one module per area (`nodes`, `jobs`, `agent_api`, `energy`, `hardware`, `mcp_tokens`, `scheduling`, `system`).
  - `external_api/` — `/v1` OpenAI-compatible (`openai_compat`) and `/api/v1` native (`rest_v1`) routes, plus `auth`, `schemas`, `resolution`, `jobs`.
  - `scheduler/` — dynamic scheduler split by concern: `policy`, `cache`, `throughput`, `node_state`, `evaluation`, `dispatch`, `insight`.
  - Shared logic lives in services (`cluster_service`, `job_service`, `node_control`) so console and External API routes never call each other.
  - Tests patch runtime handles on their owning module (`app.db.Session`, `app.ssh_telemetry.ssh_telemetry`, `app.webhooks`, `app.artifacts`), not on `app.main`.
- `backend/migrations/` — Alembic PostgreSQL migrations.
- `backend/tests/` — Isolated PostgreSQL integration/unit tests and live MCP smoke test.
- `frontend/` — React + TypeScript + Vite bilingual Web Console (`zh-TW` / `en`) served behind Nginx.
- `mcp-package/` — Standalone `gpu-control-center-mcp` stdio-to-HTTP bridge package for `uvx`.
- `scripts/` — Startup, shutdown, demo mode, host agent installers, and contention benchmark scripts.
- `docs/` — External API and MCP integration guides (English & Traditional Chinese).

---

## Pull Request Checklist

Before opening a PR, please verify:

- [ ] Changes respect the single central queue invariant (no parallel state in UI or MCP).
- [ ] Any database schema change includes a tested Alembic migration (`alembic upgrade head`).
- [ ] `make test` passes with zero failures.
- [ ] `make test-mcp` passes (when touching MCP, auth, scheduler, or job lifecycle).
- [ ] `cd frontend && npm run build` passes cleanly (when touching `frontend/`).
- [ ] Documentation (`README.md`, `README.zh-TW.md`, `docs/`) is updated if endpoints, env vars, or behavior changed.
- [ ] No `.env`, tokens, database volumes, or temporary artifacts are staged in Git.

---

## Reporting Bugs & Requesting Features

- **Bugs**: Open an issue using the [Bug Report template](.github/ISSUE_TEMPLATE/bug_report.yml) with reproduction steps, runtime versions (Ollama / LM Studio / ComfyUI), and relevant logs (`make logs`).
- **Feature Requests**: Use the [Feature Request template](.github/ISSUE_TEMPLATE/feature_request.yml) and describe the concrete multi-app or multi-agent GPU workflow it unlocks.
- **Security Issues**: Please do **not** open a public issue. Follow [SECURITY.md](SECURITY.md).
