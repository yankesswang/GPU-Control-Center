from alembic import context
from app.db import engine, Base
from app import models  # noqa: F401 - registers all tables on Base.metadata

with engine.connect() as connection:
    context.configure(connection=connection, target_metadata=Base.metadata)
    with context.begin_transaction():
        context.run_migrations()
