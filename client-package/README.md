# GPU Control Center Python client

Install with `python -m pip install ./client-package` from the GPU Control Center repository.

```python
import os
from uuid import uuid4

from gpu_control_center_client import GCCClient

client = GCCClient("http://localhost:8088", token=os.getenv("GCC_API_TOKEN", ""), source="my-app")
key = uuid4().hex  # Persist this per logical submission before submitting.
job = client.submit_text(
    {"model": "auto", "messages": [{"role": "user", "content": "Summarize this."}]},
    idempotency_key=key,
)
final = client.wait(job.id, initial=job, on_update=lambda j: print(j.status, j.progress))
if final.status == "completed":
    print(final.result.get("text"))
```

The client supports generic `submit()`, `submit_text()`, `get_job()`, `wait()` and `cancel()`.
Progress is GCC’s 0–100 value. For programmatic cancellation, pass a `cancel_requested`
callback to `wait()`. It sends a cancellation request and follows the job until GCC
returns a terminal state. The caller supplies the time budget and owns application state.

If tracking fails, `GCCUncertainError` carries the known job ID or submission key.
Resume by polling the original job ID or replaying the original payload with the same
source and idempotency key. Use a fresh key only for a new logical submission.
