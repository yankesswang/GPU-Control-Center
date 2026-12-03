"""Shared job/event serialization helpers used by the console API, External API and services."""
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


def public_job_dict(job) -> dict:
    data = encode(job)
    params = data.get('parameters')
    if isinstance(params, dict) and 'webhook_secret' in params:
        clean_params = dict(params)
        clean_params.pop('webhook_secret', None)
        data['parameters'] = clean_params
    return data
