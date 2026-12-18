"""Store the cloud API reference rates used by the savings estimate in tariff_settings.

They were fixed defaults overridable only through CLOUD_REF_* environment variables; now the
console edits them. Existing rows get the OpenAI mid-tier preset (prices of 2026-12-18).
"""
from alembic import op
import sqlalchemy as sa

revision = '0031'
down_revision = '0030'
branch_labels = None
depends_on = None


def upgrade():
    op.add_column('tariff_settings', sa.Column('cloud_ref_preset', sa.String(40), nullable=False, server_default='openai_mid'))
    op.add_column('tariff_settings', sa.Column('cloud_ref_input_usd_per_1m', sa.Float(), nullable=False, server_default='2.0'))
    op.add_column('tariff_settings', sa.Column('cloud_ref_output_usd_per_1m', sa.Float(), nullable=False, server_default='10.0'))
    op.add_column('tariff_settings', sa.Column('cloud_ref_embed_usd_per_1m', sa.Float(), nullable=False, server_default='0.02'))
    op.add_column('tariff_settings', sa.Column('cloud_ref_image_usd_each', sa.Float(), nullable=False, server_default='0.053'))
    op.add_column('tariff_settings', sa.Column('cloud_ref_fx_rate', sa.Float(), nullable=True))


def downgrade():
    for column in (
        'cloud_ref_fx_rate', 'cloud_ref_image_usd_each', 'cloud_ref_embed_usd_per_1m',
        'cloud_ref_output_usd_per_1m', 'cloud_ref_input_usd_per_1m', 'cloud_ref_preset',
    ):
        op.drop_column('tariff_settings', column)
