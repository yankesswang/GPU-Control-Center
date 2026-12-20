"""Keep non-GPU temperature sensors separate from GPU statistics."""
from alembic import op
import sqlalchemy as sa

revision = '0017'
down_revision = '0016'
branch_labels = None
depends_on = None


def upgrade():
    op.add_column('hardware_samples', sa.Column('sensor_temps', sa.JSON(), nullable=True))


def downgrade():
    op.drop_column('hardware_samples', 'sensor_temps')
