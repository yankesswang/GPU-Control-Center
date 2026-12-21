"""Hardware history analytics, events and CSV export."""
from typing import Literal

from fastapi import APIRouter, HTTPException, Response
from sqlalchemy import select

from .. import db as database
from ..hardware_history import compute_hardware_analytics, export_hardware_csv
from ..job_records import encode
from ..models import (
    HardwareEvent,
    Node,
    now,
)
from ..schemas import HardwareEventAck, HardwareEventInput

router = APIRouter()


@router.get('/api/hardware/analytics')
def hardware_analytics(
    range: Literal['15m', '1h', '6h', '24h', '7d', '30d', '90d', 'all'] = '24h',
    node_id: str | None = None,
    gpu_index: int | None = None,
    include_simulated: bool = False,
):
    with database.Session.begin() as db:
        return compute_hardware_analytics(
            db,
            range_key=range,
            node_id=node_id or None,
            gpu_index=gpu_index,
            include_simulated=include_simulated,
        )


@router.get('/api/hardware/events')
def list_hardware_events(
    limit: int = 100,
    node_id: str | None = None,
    severity: Literal['info', 'warning', 'critical'] | None = None,
    only_unacknowledged: bool = False,
    include_simulated: bool = False,
):
    with database.Session() as db:
        stmt = select(HardwareEvent).order_by(HardwareEvent.recorded_at.desc()).limit(max(1, min(limit, 500)))
        if node_id:
            stmt = stmt.where(HardwareEvent.node_id == node_id)
        if severity:
            stmt = stmt.where(HardwareEvent.severity == severity)
        if only_unacknowledged:
            stmt = stmt.where(HardwareEvent.acknowledged.is_(False))
        if not include_simulated:
            stmt = stmt.where(HardwareEvent.simulated.is_(False))
        return [encode(e) for e in db.scalars(stmt).all()]


@router.post('/api/hardware/events', status_code=201)
def create_hardware_event(body: HardwareEventInput):
    with database.Session.begin() as db:
        node = db.get(Node, body.node_id)
        node_name = node.name if node else body.node_id
        ev = HardwareEvent(
            recorded_at=now(),
            node_id=body.node_id,
            node_name=node_name,
            gpu_index=body.gpu_index,
            severity=body.severity,
            event_type=body.event_type.strip(),
            message=body.message.strip(),
            acknowledged=body.severity == 'info',
            simulated=bool(node and node.mode == 'demo'),
        )
        db.add(ev)
        db.flush()
        return encode(ev)


@router.patch('/api/hardware/events/{event_id}/ack')
def ack_hardware_event(event_id: str, body: HardwareEventAck):
    with database.Session.begin() as db:
        ev = db.get(HardwareEvent, event_id, with_for_update=True)
        if not ev:
            raise HTTPException(404, 'Hardware event not found')
        ev.acknowledged = body.acknowledged
        db.flush()
        return encode(ev)


@router.post('/api/hardware/events/ack-all')
def ack_all_hardware_events(node_id: str | None = None):
    with database.Session.begin() as db:
        stmt = select(HardwareEvent).where(HardwareEvent.acknowledged.is_(False))
        if node_id:
            stmt = stmt.where(HardwareEvent.node_id == node_id)
        rows = db.scalars(stmt).all()
        for ev in rows:
            ev.acknowledged = True
        return {'ok': True, 'acknowledged_count': len(rows)}


@router.delete('/api/hardware/events/{event_id}')
def delete_hardware_event(event_id: str):
    with database.Session.begin() as db:
        ev = db.get(HardwareEvent, event_id, with_for_update=True)
        if not ev:
            raise HTTPException(404, 'Hardware event not found')
        db.delete(ev)
        return {'ok': True, 'id': event_id}


@router.get('/api/hardware/export')
def export_hardware(
    target: Literal['timeseries', 'gpus', 'events'] = 'timeseries',
    range: Literal['15m', '1h', '6h', '24h', '7d', '30d', '90d', 'all'] = '24h',
    node_id: str | None = None,
    gpu_index: int | None = None,
    include_simulated: bool = False,
):
    with database.Session.begin() as db:
        csv_text, filename = export_hardware_csv(
            db,
            target=target,
            range_key=range,
            node_id=node_id or None,
            gpu_index=gpu_index,
            include_simulated=include_simulated,
        )
    return Response(
        content=csv_text.encode('utf-8'),
        media_type='text/csv; charset=utf-8',
        headers={'Content-Disposition': f'attachment; filename="{filename}"'},
    )
