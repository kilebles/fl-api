"""One async SQLAlchemy engine for every table (SQLite locally, Postgres later — same code).

A file SQLite database gets a fresh connection per session (NullPool): a fixed pool of 5 + 10 connections ran dry on
the server (requests cut off mid-query did not give theirs back), and then every request waited 30 s for a free one
while the job kept generating. Opening a SQLite connection costs about a millisecond.
"""

import sqlite3
import time
from pathlib import Path

from loguru import logger
from sqlalchemy import inspect, text
from sqlalchemy.engine import Connection, make_url
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy.pool import NullPool


class Base(DeclarativeBase):
    pass


class Database:
    def __init__(self, url: str) -> None:
        parsed = make_url(url)
        backend = parsed.get_backend_name()
        self.is_postgres: bool = backend.startswith("postgresql")
        options: dict = {}
        if backend == "sqlite":
            options["connect_args"] = {"timeout": 30, "check_same_thread": False}
            if parsed.database not in (None, "", ":memory:"):
                options["poolclass"] = NullPool
        else:
            options["pool_pre_ping"] = True
            options["pool_size"] = 10
            options["max_overflow"] = 10
        self.engine: AsyncEngine = create_async_engine(url, **options)
        self.session = async_sessionmaker(self.engine, expire_on_commit=False)

    async def init(self) -> None:
        """Create missing tables (and the SQLite file's folder). Models must be imported first."""
        parsed = make_url(self.engine.url)
        if parsed.get_backend_name() == "sqlite" and parsed.database not in (None, "", ":memory:"):
            Path(parsed.database).parent.mkdir(parents=True, exist_ok=True)
        moved = 0
        async with self.engine.begin() as conn:
            if parsed.get_backend_name() == "sqlite":
                await conn.execute(text("PRAGMA journal_mode=WAL"))
                await conn.execute(text("PRAGMA busy_timeout = 30000"))
            await conn.run_sync(Base.metadata.create_all)
            await conn.run_sync(_add_missing_columns)
            if parsed.get_backend_name() == "sqlite":
                moved = await conn.run_sync(_move_tail_columns)
            await conn.run_sync(_add_missing_indexes)
        if moved:
            await self._vacuum()

    async def _vacuum(self) -> None:
        """Give back the pages a moved column left free (the file doubles otherwise). Best effort: needs no other
        connection and its own autocommit one — VACUUM cannot run inside a transaction."""
        started = time.monotonic()
        try:
            async with self.engine.connect() as conn:
                auto = await conn.execution_options(isolation_level="AUTOCOMMIT")
                await auto.execute(text("VACUUM"))
            logger.info(f"[db] vacuum after moving columns: {time.monotonic() - started:.1f}s")
        except SQLAlchemyError as e:
            logger.warning(f"[db] vacuum skipped: {e}")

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


TAIL_SUFFIX = "__tail"


def _move_tail_columns(conn: Connection) -> int:
    """SQLite: a column marked `info={"tail": True}` (a big JSON) is kept as the last column of its table.

    SQLite stores a row as one record and reaches a column by walking everything before it, overflow pages included:
    with megabytes of JSON in the middle, reading `created_at` after it reads the whole JSON. Columns added later
    (`_add_missing_columns`) land after it too, so this runs again after such an addition.

    The move is ADD COLUMN → UPDATE → DROP COLUMN → RENAME COLUMN: the table, its indexes and the rows other tables
    refer to stay in place. Only ADD COLUMN is committed on its own (sqlite3 opens a transaction on the UPDATE), so an
    interrupted move leaves the spare column behind and the next start carries on from it. On the server: 21 s for
    455 MB of rows. A failure leaves the table as it was — the API works, only slower. Returns the columns moved."""
    if sqlite3.sqlite_version_info < (3, 35):  # no DROP COLUMN
        return 0
    moved = 0
    for table in Base.metadata.sorted_tables:
        for column in table.columns:
            if not column.info.get("tail"):
                continue
            try:
                moved += _move_last(conn, table.name, column.name, column.type.compile(dialect=conn.dialect))
            except SQLAlchemyError as e:
                logger.warning(f"[db] could not move {table.name}.{column.name} to the end: {e}")
    return moved


def _move_last(conn: Connection, table: str, name: str, kind: str) -> int:
    names = [c["name"] for c in inspect(conn).get_columns(table)]
    spare = name + TAIL_SUFFIX
    if spare in names and name in names and names[-1] != spare:
        # an interrupted move left the spare and a column was added after it: the copy starts again at the end
        conn.execute(text(f'ALTER TABLE {table} DROP COLUMN "{spare}"'))
        names.remove(spare)
    if spare not in names and (name not in names or names[-1] == name):
        return 0
    started = time.monotonic()
    if name in names:
        if spare not in names:
            conn.execute(text(f'ALTER TABLE {table} ADD COLUMN "{spare}" {kind}'))
        try:
            conn.execute(text(f'UPDATE {table} SET "{spare}" = "{name}"'))
            conn.execute(text(f'ALTER TABLE {table} DROP COLUMN "{name}"'))
        except SQLAlchemyError:
            # the original column is still there: drop the copy, or the table keeps the JSON twice until the next start
            if name in [c["name"] for c in inspect(conn).get_columns(table)]:
                conn.execute(text(f'ALTER TABLE {table} DROP COLUMN "{spare}"'))
            raise
    conn.execute(text(f'ALTER TABLE {table} RENAME COLUMN "{spare}" TO "{name}"'))
    logger.info(f"[db] moved {table}.{name} to the end of the table: {time.monotonic() - started:.1f}s")
    return 1


def _add_missing_indexes(conn: Connection) -> None:
    """Indexes added to a model later are created on its existing table (`create_all` only makes them for new tables)."""
    inspector = inspect(conn)
    for table in Base.metadata.sorted_tables:
        existing = {i["name"] for i in inspector.get_indexes(table.name)}
        for index in table.indexes:
            if index.name and index.name not in existing:
                index.create(conn)
                logger.info(f"[db] added index {index.name}")
