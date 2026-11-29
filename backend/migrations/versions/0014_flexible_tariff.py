"""Add flexible tariff billing options: tiered rates, 3-tier multi-window TOU, seasonal toggle, fixed charge, and tax."""
import json
from alembic import op
import sqlalchemy as sa

revision = '0014'
down_revision = '0013'
branch_labels = None
depends_on = None

DEFAULT_TOU_SCHEDULE_JSON = json.dumps({
    'weekday': [
        {'start': 16, 'end': 22, 'tier': 'peak'},
        {'start': 9, 'end': 16, 'tier': 'mid_peak'},
        {'start': 22, 'end': 24, 'tier': 'mid_peak'},
    ],
    'saturday': [
        {'start': 9, 'end': 24, 'tier': 'mid_peak'},
    ],
    'sunday': [],
})

DEFAULT_TIERED_RATES_JSON = json.dumps([
    {'up_to_kwh': 120, 'rate': 1.68, 'non_summer_rate': 1.68},
    {'up_to_kwh': 330, 'rate': 2.45, 'non_summer_rate': 2.16},
    {'up_to_kwh': 500, 'rate': 3.70, 'non_summer_rate': 3.03},
    {'up_to_kwh': 700, 'rate': 5.04, 'non_summer_rate': 4.14},
    {'up_to_kwh': 1000, 'rate': 6.24, 'non_summer_rate': 5.07},
    {'up_to_kwh': None, 'rate': 8.46, 'non_summer_rate': 6.63},
])


def upgrade():
    op.add_column(
        'tariff_settings',
        sa.Column('use_seasonal_rates', sa.Boolean(), nullable=False, server_default='true'),
    )
    op.add_column(
        'tariff_settings',
        sa.Column('mid_peak_rate', sa.Float(), nullable=False, server_default='4.46'),
    )
    op.add_column(
        'tariff_settings',
        sa.Column('non_summer_mid_peak_rate', sa.Float(), nullable=False, server_default='4.06'),
    )
    op.add_column(
        'tariff_settings',
        sa.Column('tou_schedule', sa.JSON(), nullable=False, server_default=DEFAULT_TOU_SCHEDULE_JSON),
    )
    op.add_column(
        'tariff_settings',
        sa.Column('non_summer_tou_schedule', sa.JSON(), nullable=True),
    )
    op.add_column(
        'tariff_settings',
        sa.Column('billing_cycle_months', sa.Integer(), nullable=False, server_default='1'),
    )
    op.add_column(
        'tariff_settings',
        sa.Column('tiered_baseline_kwh', sa.Float(), nullable=False, server_default='0.0'),
    )
    op.add_column(
        'tariff_settings',
        sa.Column('tiered_rates', sa.JSON(), nullable=False, server_default=DEFAULT_TIERED_RATES_JSON),
    )
    op.add_column(
        'tariff_settings',
        sa.Column('fixed_monthly_charge', sa.Float(), nullable=False, server_default='0.0'),
    )
    op.add_column(
        'tariff_settings',
        sa.Column('tax_rate_pct', sa.Float(), nullable=False, server_default='0.0'),
    )
    # Preserve prior behavior for existing tou_custom deployments (non-seasonal unless explicitly enabled)
    op.execute("UPDATE tariff_settings SET use_seasonal_rates = false WHERE tariff_mode = 'tou_custom'")


def downgrade():
    op.drop_column('tariff_settings', 'tax_rate_pct')
    op.drop_column('tariff_settings', 'fixed_monthly_charge')
    op.drop_column('tariff_settings', 'tiered_rates')
    op.drop_column('tariff_settings', 'tiered_baseline_kwh')
    op.drop_column('tariff_settings', 'billing_cycle_months')
    op.drop_column('tariff_settings', 'non_summer_tou_schedule')
    op.drop_column('tariff_settings', 'tou_schedule')
    op.drop_column('tariff_settings', 'non_summer_mid_peak_rate')
    op.drop_column('tariff_settings', 'mid_peak_rate')
    op.drop_column('tariff_settings', 'use_seasonal_rates')
