"""One async SQLAlchemy engine for every table (SQLite locally, Postgres later — same code).

A file SQLite database gets a fresh connection per session (NullPool): a fixed pool of 5 + 10 connections ran dry on
the server (requests cut off mid-query did not give theirs back), and then every request waited 30 s for a free one
while the job kept generating. Opening a SQLite connection costs about a millisecond.
"""

from pathlib import Path

from loguru import logger
from sqlalchemy import inspect, text
from sqlalchemy.engine import Connection, make_url
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy.pool import NullPool


class Base(DeclarativeBase):
    pass


class Database:
    def __init__(self, url: str) -> None:
        parsed = make_url(url)
        connect_args = None
        options: dict = {}
        if parsed.get_backend_name() == "sqlite":
            connect_args = {"timeout": 30, "check_same_thread": False}
            if parsed.database not in (None, "", ":memory:"):
                options["poolclass"] = NullPool
        self.engine: AsyncEngine = create_async_engine(url, connect_args=connect_args, **options)
        self.session = async_sessionmaker(self.engine, expire_on_commit=False)

    async def init(self) -> None:
        """Create missing tables (and the SQLite file's folder). Models must be imported first."""
        parsed = make_url(self.engine.url)
        if parsed.get_backend_name() == "sqlite" and parsed.database not in (None, "", ":memory:"):
            Path(parsed.database).parent.mkdir(parents=True, exist_ok=True)
        async with self.engine.begin() as conn:
            if parsed.get_backend_name() == "sqlite":
                await conn.execute(text("PRAGMA journal_mode=WAL"))
                await conn.execute(text("PRAGMA busy_timeout = 30000"))
            await conn.run_sync(Base.metadata.create_all)
            await conn.run_sync(_add_missing_columns)
            await conn.run_sync(_add_missing_indexes)

    async def close(self) -> None:
        await self.engine.dispose()


def _add_missing_columns(conn: Connection) -> None:
    """Additive migration: columns added to a model later are added to its existing table (nullable)."""
    inspector = inspect(conn)
    for table in Base.metadata.sorted_tables:
        existing = {c["name"] for c in inspector.get_columns(table.name)}
        for column in table.columns:
            if column.name in existing:
                continue
            kind = column.type.compile(dialect=conn.dialect)
            conn.execute(text(f'ALTER TABLE {table.name} ADD COLUMN "{column.name}" {kind}'))
            logger.info(f"[db] added column {table.name}.{column.name}")


def _add_missing_indexes(conn: Connection) -> None:
    """Indexes added to a model later are created on its existing table (`create_all` only makes them for new tables)."""
    inspector = inspect(conn)
    for table in Base.metadata.sorted_tables:
        existing = {i["name"] for i in inspector.get_indexes(table.name)}
        for index in table.indexes:
            if index.name and index.name not in existing:
                index.create(conn)
                logger.info(f"[db] added index {index.name}")
