# Digital KOL native image jobs

Native host agents can advertise `dkol:minimax` and `dkol:qwen` when an operator-installed
Digital KOL environment and its model files are available. Set `DKOL_ROOT` on each native
agent to that installation; restart the agent after installation. Use a 90-second service
stop deadline so the agent can confirm termination of an active systemd render service.
HTTP-only remote workers do not execute local Digital KOL code.

`POST /api/v1/dkol/images/generate` uses the existing External API infer role, source
attribution, admission control, PostgreSQL jobs, idempotency and central scheduler.
The body contains `model` (`dkol:minimax` or `dkol:qwen`), `params` (Digital KOL
GenerateRequest fields), optional base64 `reference_image`, `name` and `source`.
Send `Idempotency-Key` and retain the returned `job_id` across client restarts.
Clients cannot supply an executable, command line, working directory or output path.

The scheduler checks the base runner capability and required `dkol.lora:<id>` and
`dkol.pose:<id>` tags. The installed runner resolves models and LoRAs locally and revalidates
the request before starting. Only hosts advertising matching identifiers can claim the job;
install matching assets/catalogs before expecting another host to execute the same recipe.
No hard GPU memory reservation or explicit GPU placement is implied.

Progress appears in the existing Jobs UI. Completed jobs contain `images` (GCC artifacts),
`generation` (native result metadata), and `files` (metadata-to-artifact mapping).
Files are confined to the operator-configured Digital KOL data directory. Generation runs
in a deterministic systemd unit `dkol-gcc-<GCC job UUID>`. Cancellation and cleanup must
confirm that unit and its adapter have stopped; otherwise the job remains unconfirmed and
the central host slot stays reserved. Optional Digital KOL scoring happens after the render
slot is released, separately from this image-generation job.
