"""Shared job/event serialization helpers used by the console API, External API and services."""
from sqlalchemy import inspect

from .models import Event

# Jobs holding (or possibly holding) a host execution slot.
ACTIVE = ('running', 'cancelling', 'unknown')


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
