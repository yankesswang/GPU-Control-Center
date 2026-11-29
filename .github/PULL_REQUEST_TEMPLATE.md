## Summary

<!-- Briefly describe what this PR changes and why. Link related issues (e.g., Fixes #123). -->

## Type of Change

- [ ] Bug fix (non-breaking change fixing an issue)
- [ ] New feature (non-breaking change adding functionality)
- [ ] Breaking change (fix or feature causing existing behavior/API to change)
- [ ] Documentation / Community health update
- [ ] Refactor / Tests / CI

## Architecture & Honesty Check

- [ ] Queue ownership and job transitions remain exclusively in the FastAPI central API + PostgreSQL (no parallel queues in UI or MCP).
- [ ] Any database schema change includes an Alembic migration preserving existing volumes.
- [ ] Demo / simulated behavior remains explicitly labeled `simulated`.
- [ ] Documentation and UI accurately reflect current scheduling boundaries (1 slot per host; no unverified hard VRAM reservation claims).
- [ ] No `.env`, tokens, artifacts, or database files are included.

## Verification

<!-- Describe the tests and manual checks you ran. -->

- [ ] `make test` (isolated PostgreSQL integration & unit tests)
- [ ] `make test-mcp` (live MCP → API → worker smoke test, if applicable)
- [ ] `cd frontend && npm run build` (if touching `frontend/`)

## Screenshots / Notes (optional)

<!-- Attach screenshots for UI changes or curl/API examples for endpoint changes. -->
