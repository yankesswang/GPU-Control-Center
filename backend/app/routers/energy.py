"""Energy analytics, tariffs, bills and CSV export."""
from typing import Literal

from fastapi import APIRouter, HTTPException, Response
from sqlalchemy import select

from .. import db as database
from ..energy import (
    TARIFF_PRESETS,
    compute_energy_analytics,
    export_energy_csv,
    get_or_create_tariff,
    list_tariff_presets,
)
from ..job_records import encode
from ..models import (
    ElectricityBill,
    now,
)
from ..schemas import BillInput, TariffUpdate

router = APIRouter()


@router.get('/api/energy/analytics')
def energy_analytics(
    range: Literal['1h', '6h', '24h', '7d', '30d', '90d', 'all'] = '24h',
    node_id: str | None = None,
    include_simulated: bool = False,
):
    with database.Session.begin() as db:
        return compute_energy_analytics(db, range_key=range, node_id=node_id or None, include_simulated=include_simulated)


@router.get('/api/energy/presets')
def get_energy_presets():
    return {'presets': list_tariff_presets()}


@router.get('/api/energy/tariff')
def get_energy_tariff():
    with database.Session.begin() as db:
        return encode(get_or_create_tariff(db))


@router.put('/api/energy/tariff')
def update_energy_tariff(body: TariffUpdate):
    with database.Session.begin() as db:
        tariff = get_or_create_tariff(db)
        if body.apply_preset:
            for field, value in TARIFF_PRESETS[body.apply_preset]['settings'].items():
                setattr(tariff, field, value)
        updates = body.model_dump(exclude_unset=True, exclude={'apply_preset'})
        for field, value in updates.items():
            setattr(tariff, field, value)
        tariff.updated_at = now()
        db.flush()
        return encode(tariff)


@router.get('/api/energy/bills')
def list_energy_bills():
    with database.Session() as db:
        bills = db.scalars(select(ElectricityBill).order_by(ElectricityBill.billing_date.desc(), ElectricityBill.created_at.desc())).all()
        return [encode(b) for b in bills]


@router.post('/api/energy/bills', status_code=201)
def create_energy_bill(body: BillInput):
    with database.Session.begin() as db:
        bill = ElectricityBill(**body.model_dump())
        db.add(bill)
        db.flush()
        return encode(bill)


@router.put('/api/energy/bills/{bill_id}')
def update_energy_bill(bill_id: str, body: BillInput):
    with database.Session.begin() as db:
        bill = db.get(ElectricityBill, bill_id, with_for_update=True)
        if not bill:
            raise HTTPException(404, 'Bill record not found')
        for field, value in body.model_dump().items():
            setattr(bill, field, value)
        db.flush()
        return encode(bill)


@router.delete('/api/energy/bills/{bill_id}')
def delete_energy_bill(bill_id: str):
    with database.Session.begin() as db:
        bill = db.get(ElectricityBill, bill_id, with_for_update=True)
        if not bill:
            raise HTTPException(404, 'Bill record not found')
        db.delete(bill)
        return {'ok': True, 'id': bill_id}


@router.get('/api/energy/export')
def export_energy(
    target: Literal['timeseries', 'bills', 'gpu'] = 'timeseries',
    range: Literal['1h', '6h', '24h', '7d', '30d', '90d', 'all'] = '24h',
    node_id: str | None = None,
    include_simulated: bool = False,
):
    with database.Session.begin() as db:
        csv_text, filename = export_energy_csv(
            db, target=target, range_key=range, node_id=node_id or None, include_simulated=include_simulated
        )
    return Response(
        content=csv_text.encode('utf-8'),
        media_type='text/csv; charset=utf-8',
        headers={'Content-Disposition': f'attachment; filename="{filename}"'},
    )
