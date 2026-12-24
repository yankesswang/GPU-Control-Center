"""Shared job/event serialization helpers used by the console API, External API and services."""
import json

from sqlalchemy import case, inspect

from .models import Event, Job

# Jobs holding (or possibly holding) a host execution slot.
ACTIVE = ('running', 'cancelling', 'unknown')


def job_queue_order():
    """Order active jobs first, then queued jobs in dispatch order, then finished history newest-first."""
    status_rank = case(
        (Job.status == 'running', 0),
        (Job.status == 'cancelling', 1),
        (Job.status == 'unknown', 2),
        (Job.status == 'queued', 3),
        else_=4,
    )
    queued_priority = case((Job.status == 'queued', -Job.priority), else_=0)
    queued_created = case((Job.status == 'queued', Job.created_at), else_=None)
    return (
        status_rank.asc(),
        queued_priority.asc(),
        queued_created.asc().nulls_last(),
        Job.created_at.desc(),
    )


def record(db, job, message):
    db.add(Event(job_id=job.id, message=message))


def encode(obj):
    return {c.key: getattr(obj, c.key) for c in inspect(obj).mapper.column_attrs}


# Central-API bookkeeping kept inside runtime_state; never part of the public job view.
INTERNAL_RUNTIME_KEYS = ('last_progress_at', 'claim_unanswered', 'lost_claims')


def public_job_dict(job) -> dict:
    data = encode(job)
    state = data.get('runtime_state')
    if isinstance(state, dict) and any(k in state for k in INTERNAL_RUNTIME_KEYS):
        data['runtime_state'] = {k: v for k, v in state.items() if k not in INTERNAL_RUNTIME_KEYS}
    params = data.get('parameters')
    if isinstance(params, dict) and 'webhook_secret' in params:
        clean_params = dict(params)
        clean_params.pop('webhook_secret', None)
        data['parameters'] = clean_params
    return data


# List view: the console polls /api/jobs every few seconds, and a full row can
# carry megabytes (chat ``messages``, embedding ``input``/``embeddings``,
# generated ``text``). The summary keeps every small field and replaces bulky
# ones, so a 100-row page stays in the hundreds of KB. The detail endpoint
# (/api/jobs/{id}) still returns the full record.
SUMMARY_TEXT_LIMIT = 240
SUMMARY_VALUE_LIMIT = 2048


def _summary_value(value):
    if isinstance(value, str):
        return value if len(value) <= SUMMARY_TEXT_LIMIT else value[:SUMMARY_TEXT_LIMIT] + '…'
    if isinstance(value, (list, dict)):
        try:
            size = len(json.dumps(value, default=str))
        except (TypeError, ValueError):
            return None
        if size <= SUMMARY_VALUE_LIMIT:
            return value
        if isinstance(value, list):
            # Keep the length (e.g. image count) without the payload.
            return [None] * len(value) if len(value) <= 64 else None
        return None
    return value


def summary_job_dict(job) -> dict:
    data = public_job_dict(job)
    for key in ('parameters', 'runtime_state', 'result'):
        section = data.get(key)
        if isinstance(section, dict):
            data[key] = {k: _summary_value(v) for k, v in section.items()}
        elif section is not None:
            data[key] = _summary_value(section)
    data['summary'] = True
    return data


def strip_nul(value):
    """Drop NUL characters from client-supplied job parameters.

    PostgreSQL cannot convert ``\\u0000`` in a json value to text, so one job
    whose prompt or embedding input carried a NUL (seen in a PDF-extracted
    resume) made every later ``parameters ->> ...`` query that scanned it fail,
    and the host's /claim endpoint returned 500 until the row was repaired.
    """
    if isinstance(value, str):
        return value.replace('\x00', '') if '\x00' in value else value
    if isinstance(value, dict):
        return {strip_nul(k): strip_nul(v) for k, v in value.items()}
    if isinstance(value, list):
        return [strip_nul(v) for v in value]
    return value

