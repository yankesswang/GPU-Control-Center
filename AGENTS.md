# GPU Control Center

@/home/trx50/.codex/RTK.md

- This is the development repository for GPU Control Center.
- Keep queue ownership and task transitions in the central API. MCP and GUI call the same API; do not create parallel task state in either client.
- Demo metrics and demo execution must remain explicitly labeled simulated. The native host agent currently executes real Ollama jobs. Do not claim GPU placement or hard VRAM reservation; the scheduler currently grants one slot per host.
- Use Alembic migrations for schema changes, preserving existing volumes.
- Use `make test` for isolated PostgreSQL integration tests and `make test-mcp` for the live protocol/worker smoke test.
- Do not commit `.env`, tokens, generated artifacts, or database data.
- On this host use `scripts/stop.sh` for shutdown; Docker may fail to send signals directly. Do not restart the shared Docker daemon.

## Experiment / Debug Log (local only, gitignored)

When an experiment, test run, deployment, or debugging session hits a problem (unexpected failure, wrong result, flaky behavior, environment issue), record the process in `.experiment-logs/` before moving on. This directory is gitignored: never commit it, never `git add -f` it, and never copy its contents into tracked docs or commit messages unless the user asks.

- One file per issue: `.experiment-logs/YYYY-MM-DD-<short-slug>.md`. If a file for the same issue already exists, append to it instead of creating a new one.
- Write the log while working, not only at the end, so a failed or interrupted session still leaves a trail.
- Use this structure:

```markdown
# <Short problem title>
- Date: YYYY-MM-DD
- Status: open | resolved | workaround | abandoned
- Area: scheduler / agent / external_api / frontend / infra / ...

## Context
What was being tried, on which host/branch, with which config or command.

## Symptom
Exact error output, logs, job IDs, metrics. Paste the real text; do not paraphrase.

## Attempts
1. What was tried → what happened (include commands).
2. ...

## Root cause
What actually caused it, or "unknown" with the best current hypothesis.

## Resolution / Next steps
The fix (files touched, commit if any), workaround, or what to try next.
```

- Record failed attempts too; they are the most useful part.
- Do not put secrets, tokens, or `.env` values in logs; redact them.
- Before debugging a problem, check `.experiment-logs/` for an earlier entry on the same issue.
