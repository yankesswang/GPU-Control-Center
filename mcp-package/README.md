# gpu-control-center-mcp

Standalone **stdio-to-Streamable-HTTP** [Model Context Protocol (MCP)](https://modelcontextprotocol.io/) bridge for [GPU Control Center](https://github.com/yankesswang/GPU-Control-Center).

Connect stdio-based AI agent hosts (Claude Desktop, Cursor, Windsurf, Cline, Claude Code, LangChain, and custom MCP clients) to a local or remote GPU Control Center instance with Bearer token authentication, role-based access control (RBAC), and per-token audit attribution across Ollama, LM Studio, and ComfyUI runtimes.

## Quick Start

Run directly without a permanent install using [`uvx`](https://docs.astral.sh/uv/):

```bash
uvx gpu-control-center-mcp \
  --url http://localhost:8090/mcp \
  --token gcc_mcp_your_token_here
```

Or install with `pip`:

```bash
pip install gpu-control-center-mcp
gpu-control-center-mcp --url http://localhost:8090/mcp --token gcc_mcp_your_token_here
```

Installing directly from GitHub (pre-release / development):

```bash
uvx --from "git+https://github.com/yankesswang/GPU-Control-Center.git#subdirectory=mcp-package" \
  gpu-control-center-mcp \
  --url http://localhost:8090/mcp \
  --token gcc_mcp_your_token_here
```

## Client Configuration

### Claude Desktop

Add to your `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "gpu-control-center": {
      "command": "uvx",
      "args": ["gpu-control-center-mcp"],
      "env": {
        "GPU_CONTROL_CENTER_MCP_URL": "http://localhost:8090/mcp",
        "GPU_CONTROL_CENTER_MCP_TOKEN": "gcc_mcp_your_token_here"
      }
    }
  }
}
```

### Cursor

Add to `.cursor/mcp.json` (project or global):

```json
{
  "mcpServers": {
    "gpu-control-center": {
      "command": "uvx",
      "args": ["gpu-control-center-mcp"],
      "env": {
        "GPU_CONTROL_CENTER_MCP_URL": "http://localhost:8090/mcp",
        "GPU_CONTROL_CENTER_MCP_TOKEN": "gcc_mcp_your_token_here"
      }
    }
  }
}
```

### Claude Code

Register via the stdio bridge:

```bash
claude mcp add gpu-control-center \
  -e GPU_CONTROL_CENTER_MCP_URL=http://localhost:8090/mcp \
  -e GPU_CONTROL_CENTER_MCP_TOKEN=gcc_mcp_your_token_here \
  -- uvx gpu-control-center-mcp
```

Or connect directly over Streamable HTTP (no bridge needed when your client natively supports Streamable HTTP):

```bash
claude mcp add --transport http gpu-control-center http://localhost:8090/mcp \
  --header "Authorization: Bearer gcc_mcp_your_token_here"
```

## CLI Flags & Environment Variables

| Flag | Environment Variable | Default | Description |
| :--- | :--- | :--- | :--- |
| `--url` | `GPU_CONTROL_CENTER_MCP_URL` | `http://localhost:8090/mcp` | Remote GPU Control Center Streamable HTTP MCP endpoint |
| `--token` | `GPU_CONTROL_CENTER_MCP_TOKEN` | *(empty)* | Scoped Bearer token issued from **MCP Hub** (or static `MCP_API_KEY`) |
| `--timeout` | — | `30.0` | HTTP request timeout in seconds |
| `--read-timeout` | — | `660.0` | SSE / long-running tool read timeout in seconds |

## RBAC Roles

Tokens are issued in the GPU Control Center web console under **MCP Hub** and enforce least-privilege access on the server side:

| Role | Access Level | Included Tools |
| :--- | :--- | :--- |
| `read` | Read-only observability & planning | `list_resources`, `list_nodes`, `list_models`, `list_jobs`, `get_job`, `wait_for_job`, `explain_wait`, `get_energy_analytics`, `get_scheduler_state`, `simulate_dispatch` |
| `infer` | `read` + queue execution | `run_inference`, `submit_job`, `cancel_job`, `retry_job` |
| `admin` | `infer` + model & host operations | `manage_model` (load/unload models with optional GPU placement) and full administrative tools |

All requests are forwarded to the central GPU Control Center API with the token's identity so queue ownership, SLA scheduling, and audit trails remain centralized.

## License

MIT — see [GPU Control Center](https://github.com/yankesswang/GPU-Control-Center) for full documentation.
