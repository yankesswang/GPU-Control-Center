"""Opt-in retention for high-volume history tables.

Every heartbeat (~4 s per host) writes a hardware sample and, when GPU power is
reported, a power sample; the scheduler records decision rows on every dispatch,
defer and yield. Without pruning these tables grow without bound.

Retention is OFF by default (0 = keep forever) because deleting history is not
reversible. Each table has its own setting:

    GCC_RETENTION_HARDWARE_DAYS   hardware_samples      (hardware analytics; UI ranges up to 90d)
    GCC_RETENTION_POWER_DAYS      power_samples         (energy cost history and bill reconciliation)
    GCC_RETENTION_DECISIONS_DAYS  scheduler_decisions   (scheduler audit log)

Rows are deleted in small batches so pruning never holds long locks.
"""
from __future__ import annotations

import asyncio
import logging
import os
from datetime import datetime, timedelta

from sqlalchemy import delete, select

from .models import HardwareSample, PowerSample, SchedulerDecision, now

logger = logging.getLogger(__name__)

BATCH_SIZE = 5000
MAX_BATCHES_PER_TABLE = 200  # bounds one pass to 1M rows per table
PRUNE_INTERVAL_S = 3600

TABLES = (
    ('GCC_RETENTION_HARDWARE_DAYS', HardwareSample),
    ('GCC_RETENTION_POWER_DAYS', PowerSample),
    ('GCC_RETENTION_DECISIONS_DAYS', SchedulerDecision),
)


def retention_days(env_name: str) -> int:
    try:
        return max(0, int(os.getenv(env_name, '0').strip() or '0'))
    except ValueError:
        logger.warning('Ignoring invalid %s; history is kept', env_name)
        return 0


def prune_table(session_factory, model, cutoff: datetime) -> int:
    """Delete rows older than `cutoff` in batches, one short transaction per batch."""
    removed = 0
    for _ in range(MAX_BATCHES_PER_TABLE):
        with session_factory.begin() as db:
            ids = select(model.id).where(model.recorded_at < cutoff).order_by(model.recorded_at).limit(BATCH_SIZE)
            result = db.execute(
                delete(model).where(model.id.in_(ids.scalar_subquery())).execution_options(synchronize_session=False)
            )
            batch = result.rowcount or 0
        removed += batch
        if batch < BATCH_SIZE:
            break
    return removed


def prune_history(session_factory, now_ts: datetime | None = None) -> dict[str, int]:
    ts = now_ts or now()
    summary: dict[str, int] = {}
    for env_name, model in TABLES:
        days = retention_days(env_name)
        if days <= 0:
            continue
        removed = prune_table(session_factory, model, ts - timedelta(days=days))
        summary[model.__tablename__] = removed
        if removed:
            logger.info('Retention removed %s rows older than %s days from %s', removed, days, model.__tablename__)
    return summary


async def run_retention(session_factory_getter) -> None:
    """Background loop. `session_factory_getter` is called each pass so tests can swap the session factory."""
    while True:
        try:
            await asyncio.to_thread(prune_history, session_factory_getter())
        except Exception:
            logger.exception('History retention pass failed')
        await asyncio.sleep(PRUNE_INTERVAL_S)
