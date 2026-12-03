---
name: gpu-control-center
description: Use the GPU Control Center to run work on the user's local/LAN GPUs and to inspect them. Trigger when the user wants to run a prompt or chat on a local model ("用本機模型", "local LLM", "跑在我的 GPU 上", "qwen / gpt-oss on my machine"), generate an image with ComfyUI, check GPU hosts / VRAM / temperature / loaded models, inspect or cancel queued jobs ("我的任務為什麼還沒跑"), look at power draw or electricity cost, review hardware alerts, or load/unload models. Works through the gpu-control-center MCP tools, or the `gpucc` CLI when the MCP server is not connected.
---

# GPU Control Center

GPU Control Center is a central scheduler in front of the user's GPU hosts (Ollama, LM Studio / llama-server, vLLM, llama.cpp, ComfyUI). Every job goes through one queue. **Never call Ollama, LM Studio or ComfyUI directly**: that bypasses the queue and can collide with other users' jobs.

Full parameter reference: `docs/mcp-tools.md` in the GPU Control Center repo.

## 1. Pick the interface

1. **MCP tools available** (names like `mcp__gpu-control-center__run_inference`; the prefix depends on how the server was registered): use them.
2. **Otherwise use the CLI** `gpucc` through Bash:
   - Installed: `gpucc --help`
   - Not installed: `uvx --from "git+https://github.com/yankesswang/GPU-Control-Center.git#subdirectory=mcp-package" gpucc --help`
   - Endpoint and token come from `GPU_CONTROL_CENTER_MCP_URL` (default `http://localhost:8090/mcp`) and `GPU_CONTROL_CENTER_MCP_TOKEN`. Never print or echo the token.
   - Add `--json` when you need to parse the output.
3. **Neither works** (connection refused, 401): tell the user. The server may be down, or they need to issue a token in the Web Console under "API 與 MCP". Do not fall back to calling runtimes directly.

| Task | MCP tool | CLI |
| --- | --- | --- |
| Hosts, GPUs, who holds each slot | `list_nodes` | `gpucc nodes` |
| Model catalog | `list_models(only_llm=True)` | `gpucc models --llm` |
| One prompt → answer | `run_inference` | `gpucc ask "..." [-m MODEL] [--no-think]` |
| Multi-turn conversation | `chat` | `gpucc call chat --args '{"messages":[...],"session_id":"..."}'` (non-interactive; `gpucc chat` is for humans) |
| Image | `generate_image` → `get_artifact` | `gpucc image "..." -o out.png` |
| Async / batch | `submit_job` → `wait_for_job` | `gpucc call submit_job ...` → `gpucc wait ID` |
| Job list / detail | `list_jobs`, `get_job` | `gpucc jobs`, `gpucc show ID` |
| Why still waiting | `explain_wait` | `gpucc explain ID` |
| Cancel / retry | `cancel_job`, `retry_job` | `gpucc cancel ID`, `gpucc retry ID` |
| Routing preview | `simulate_dispatch` | `gpucc call simulate_dispatch model=...` |
| Power and cost | `get_energy_analytics` | `gpucc energy --range 7d` |
| Hardware alerts / history | `get_hardware_events`, `get_hardware_analytics` | `gpucc hw events --unacked`, `gpucc hw stats` |
| Anything else | (tool directly) | `gpucc call TOOL key=value ...` |

## 2. Running inference well

- **Choose a model deliberately.** Call `list_models(only_llm=True)` first unless the user named one. Only `model_type == "llm"` can generate text; `embedding`, `reranker` and `audio` models cannot. Omitting `model` auto-picks one, which is fine for quick questions.
- **Thinking models eat `max_tokens`.** Qwen3.5 / GPT-OSS style models reason before answering, and that reasoning counts toward `max_tokens`. When the user wants a direct answer, pass `think=False` (CLI `--no-think`). When reasoning is wanted, use `max_tokens` ≥ 1000. If a job is `completed` with empty `text` but non-empty `result.thinking`, it ran out of budget: retry with `think=False` or a bigger `max_tokens`. Don't report it as a failure.
- **Multi-turn**: use `chat` with the full `messages` history, and reuse one `session_id` across turns so the scheduler routes back to the host holding that conversation's cache. Append each reply as an `assistant` turn.
- **Long or many jobs**: `submit_job` each one, then `wait_for_job`. A `timed_out: true` result means the job is still running, not that it failed. Keep the `job_id` and wait again.
- **Big inputs**: with the CLI, pipe files instead of pasting: `cat report.md | gpucc ask "summarize"`.
- **Cold loads**: a model that isn't loaded yet can take tens of seconds to load. `simulate_dispatch` shows whether a load is needed and which host would be chosen.
- **Images**: `generate_image` returns `artifact_id`s. Call `get_artifact` to actually see the picture before describing it. With the CLI, `gpucc image` saves the files and prints their paths.

## 3. Rules you must follow

- **Shared hardware.** Other people and services use these GPUs. Before cancelling, retrying or touching a job you did not submit in this session, ask the user. Check `source` in `list_jobs` to tell whose job it is.
- **Admin actions need confirmation**: `manage_model` (load/unload), `set_node_maintenance`, `set_default_runtime`, `acknowledge_hardware_events`. Say what will change (for example "unloading qwen3.8-27b from gpu-host-01 frees ~16 GB and will interrupt nothing / will make the next request cold-load") and wait for a yes. Unloading a model someone is using forces a slow reload.
- **`unknown` jobs**: the host stopped confirming that job. It still holds that host's slot until the host reports back, and it is **not** re-dispatched automatically. Never claim it finished or stopped. Report it, show `get_job` events, and let the user decide whether to cancel.
- **No ETAs.** The scheduler gives queue rank and blockers (`explain_wait`), not completion times. Don't invent one.
- **One slot per host.** The system does not guarantee GPU placement or reserve VRAM. Don't promise a job will run on a specific GPU or fit in memory.
- **Simulated data** (demo mode) is labeled `simulated`. Never present it as real measurements.
- **Tokens are secrets.** Never paste a token into output, files or commit messages.

## 4. Recipes

**"用本機模型幫我 X"**

1. `list_models(only_llm=True)`, then pick a fitting model (bigger for quality, smaller for speed), or use the one the user named.
2. `run_inference(prompt=..., model=..., max_tokens=..., think=False unless reasoning helps)`.
3. Return the text. Mention the model and host briefly.

**"GPU / 叢集狀況如何"**

1. `list_nodes`: online/offline/maintenance, VRAM used/free, temperature, the job holding each slot.
2. `list_jobs(status="queued")` and `list_jobs(status="unknown")`.
3. `get_hardware_events(only_unacknowledged=True)`.
4. Summarize in a few lines: anything hot (>85 °C), nearly full VRAM, stuck `unknown` jobs, a long queue. Or use the `cluster_health_check` MCP prompt.

**"我的任務為什麼還沒跑"**

1. `get_job(id)`: read the events timeline.
2. Still queued: `explain_wait(id)` for rank, compatible hosts and blockers.
3. Holder is `unknown`: explain the slot is held until that host reports back. Offer to cancel only with the user's OK.

**"這週電費多少 / 哪個模型最耗電"**

`get_energy_analytics(range="7d")`: report kWh, estimated cost with currency, and the top entries of `model_breakdown` / `node_breakdown`.

**"幫我生一張圖"**

`generate_image(prompt=..., width=..., height=..., seed=...)`, then `get_artifact(artifact_id)` to view it, then describe the result or offer adjustments (seed, steps, negative prompt).
