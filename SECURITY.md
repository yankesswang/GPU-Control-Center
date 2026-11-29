# Security Policy

## Supported Versions

Security fixes are applied to the latest commit on the `main` branch and included in subsequent container image builds (`ghcr.io/yankesswang/gpu-control-center-*`).

| Version / Branch | Supported |
| --- | --- |
| `main` (latest) | Yes |
| Older commits / forks | No |

---

## Security Model & Built-in Protections

GPU Control Center is designed as a **self-hosted control plane** for local workstations and private LAN clusters. Please understand the security boundaries before exposing any port beyond `localhost`:

1. **Loopback-First Binding**:
   - By default, the API (`8088`), MCP server (`8090`), and PostgreSQL (`5440`) bind to `127.0.0.1` so they are not reachable from external networks without explicit opt-in (`API_BIND_HOST`, `MCP_BIND_HOST`, `MCP_ALLOWED_HOSTS`).
   - `.env` and `.env.agent` are created with `chmod 600` and excluded from Git.

2. **Scoped RBAC Bearer Tokens (API & MCP)**:
   - Tokens issued via the Web Console (`API & MCP Hub`) are shown **only once** at creation time; PostgreSQL stores only their **SHA-256 hash**.
   - Tokens enforce both **role-based access control** (`read`, `infer`, `admin`) and **protocol scope** (`api`, `mcp`, or both).
   - Once at least one active token exists (or `MCP_REQUIRE_AUTH=true` / `MCP_API_KEY` is configured), authentication is automatically enforced on `/v1/*`, `/api/v1/*`, and `/mcp`.
   - Every authenticated request has its job `source` locked to the token's `source_tag`, preventing callers from spoofing Fair-Share priority or audit attribution.

3. **Optional Web Console Authentication**:
   - Off by default for zero-friction single-user local usage.
   - Setting `WEB_AUTH_PASSWORD` (and optionally `WEB_AUTH_USERNAME`) in `.env` enables login protection for the Web Console and management API using **HMAC-signed `HttpOnly` session cookies** and built-in **brute-force rate limiting**.
   - Always enable `WEB_AUTH_PASSWORD` (and place the console behind HTTPS) before exposing port `5180` to a shared LAN or reverse proxy.

4. **Per-Host Operation Password**:
   - Individual compute hosts can be protected with a per-host operation password hashed with `scrypt`, backed by signed `HttpOnly` cookies / header tokens and brute-force rate limiting.
   - Even `admin` MCP tokens cannot bypass a host's operation password when loading or unloading models.

5. **Webhook SSRF Guard & HMAC Verification**:
   - Outbound job completion webhooks can be signed with **HMAC-SHA256** (`X-GCC-Signature: sha256=<hex>`) using a per-request `webhook_secret`.
   - Set `GCC_WEBHOOK_BLOCK_PRIVATE=true` in `.env` for multi-tenant or internet-facing deployments to block webhooks targeting loopback, link-local, or RFC 1918 private IP addresses.

6. **Prometheus `/metrics` Protection**:
   - Set `METRICS_API_KEY` in `.env` to require `Authorization: Bearer <key>` or `X-API-Key: <key>` when scraping `GET /metrics`.

7. **Host Agent Authentication**:
   - Native host agents authenticate to the central API with a randomly generated `AGENT_TOKEN` via `X-Agent-Token`. For remote hosts over untrusted networks, tunnel agent traffic over SSH (`ssh -N -L 8088:127.0.0.1:8088 ...`), Tailscale, or WireGuard.

---

## Reporting a Vulnerability

If you discover a security vulnerability in GPU Control Center, **please do not report it through public GitHub Issues or Pull Requests**.

Instead, report it privately via one of the following channels:

1. **GitHub Security Advisories (Preferred)**: Open a private vulnerability report under the repository's **Security → Advisories → Report a vulnerability** page:
   `https://github.com/yankesswang/GPU-Control-Center/security/advisories/new`
2. If private advisories are unavailable, contact the maintainer (`@yankesswang`) directly through GitHub profile contact links and mark the subject `[SECURITY] GPU-Control-Center`.

Please include:
- A clear description of the vulnerability and its potential impact.
- Step-by-step reproduction instructions or a minimal proof-of-concept.
- Affected endpoints, configuration flags, or commit SHA.
- Any suggested mitigation or patch (optional).

### Response Expectations

- **Acknowledgment**: Within **72 hours**.
- **Triage & Fix Plan**: Within **7 days** for confirmed vulnerabilities.
- **Coordinated Disclosure**: We ask that you give us reasonable time to release a fix before publishing details. Credit will be given in the release notes unless you prefer to remain anonymous.
