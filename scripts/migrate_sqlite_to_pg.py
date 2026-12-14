"""Migrate all fl-api tables from SQLite to PostgreSQL and verify exact row-count parity.

Usage:
    DATABASE_URL=postgresql+asyncpg://... uv run python scripts/migrate_sqlite_to_pg.py --sqlite /opt/fl-api/data/fl-api.db
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import Boolean, DateTime, Integer, text

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Register all ORM models on Base.metadata before running Database.init().
import src.auth.service  # noqa: F401
import src.auth.usage  # noqa: F401
import src.avatars.service  # noqa: F401
import src.credits.service  # noqa: F401
import src.infographics.service  # noqa: F401
import src.jobs.repository  # noqa: F401
import src.projects.service  # noqa: F401
import src.prompts.service  # noqa: F401
import src.referrals.service  # noqa: F401
import src.remake.service  # noqa: F401
from src.core.db import Base, Database


def _parse_naive_dt(value: Any) -> datetime | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        dt = value
    else:
        raw = str(value).strip()
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(raw)
        except ValueError:
            for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
                try:
                    dt = datetime.strptime(raw, fmt)
                    break
                except ValueError:
                    continue
            else:
                raise
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def _convert_value(col, value: Any) -> Any:
    if value is None:
        return None
    if isinstance(col.type, DateTime):
        return _parse_naive_dt(value)
    if isinstance(col.type, Boolean):
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "t", "yes")
        return bool(value)
    return value


async def migrate(sqlite_path: Path, pg_url: str, *, batch_size: int = 2000, truncate: bool = False) -> int:
    if not sqlite_path.is_file():
        print(f"[migrate] SQLite file not found: {sqlite_path}", file=sys.stderr)
        return 1
    if not pg_url.startswith("postgresql"):
        print("[migrate] Target URL must be a PostgreSQL URL (postgresql+asyncpg://...)", file=sys.stderr)
        return 1

    pg_db = Database(pg_url)
    await pg_db.init()

    sq = sqlite3.connect(str(sqlite_path))
    sq.row_factory = sqlite3.Row
    try:
        sqlite_tables = {
            row[0]
            for row in sq.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }

        if truncate:
            async with pg_db.engine.begin() as conn:
                for table in reversed(Base.metadata.sorted_tables):
                    if table.name in sqlite_tables:
                        await conn.execute(text(f'TRUNCATE TABLE "{table.name}" RESTART IDENTITY CASCADE'))

        async with pg_db.engine.begin() as conn:
            for table in Base.metadata.sorted_tables:
                if table.name not in sqlite_tables:
                    continue
                existing_pg_count = int(
                    (await conn.execute(text(f'SELECT COUNT(*) FROM "{table.name}"'))).scalar_one()
                )
                sq_cols = {row[1] for row in sq.execute(f'PRAGMA table_info("{table.name}")').fetchall()}
                cols = [c for c in table.columns if c.name in sq_cols]
                if not cols:
                    continue

                sq_count = int(sq.execute(f'SELECT COUNT(*) FROM "{table.name}"').fetchone()[0])
                if existing_pg_count > 0:
                    if existing_pg_count == sq_count:
                        print(f"[migrate] skip already populated {table.name}: {sq_count} rows")
                        continue
                    print(
                        f"[migrate] target table {table.name} has {existing_pg_count} rows "
                        f"(sqlite has {sq_count}); pass --truncate to replace",
                        file=sys.stderr,
                    )
                    return 1

                if sq_count == 0:
                    continue

                col_sql = ", ".join(f'"{c.name}"' for c in cols)
                cursor = sq.execute(f'SELECT {col_sql} FROM "{table.name}"')
                stmt = table.insert()
                inserted = 0
                while True:
                    rows = cursor.fetchmany(batch_size)
                    if not rows:
                        break
                    payload = [
                        {c.name: _convert_value(c, row[c.name]) for c in cols}
                        for row in rows
                    ]
                    await conn.execute(stmt, payload)
                    inserted += len(payload)
                print(f"[migrate] copied {table.name}: {inserted} rows")

            for table in Base.metadata.sorted_tables:
                for col in table.primary_key.columns:
                    if isinstance(col.type, Integer) and col.autoincrement is not False:
                        seq_row = (
                            await conn.execute(
                                text("SELECT pg_get_serial_sequence(:tbl, :col)"),
                                {"tbl": table.name, "col": col.name},
                            )
                        ).scalar_one_or_none()
                        if seq_row:
                            await conn.execute(
                                text(
                                    f'SELECT setval(:seq, COALESCE((SELECT MAX("{col.name}") FROM "{table.name}"), 1), '
                                    f'(SELECT COUNT(*) > 0 FROM "{table.name}"))'
                                ),
                                {"seq": seq_row},
                            )
                            print(f"[migrate] reset sequence for {table.name}.{col.name}")

        # Verify exact row-count parity for every SQLite table known to ORM.
        mismatches = 0
        async with pg_db.engine.connect() as conn:
            for table in Base.metadata.sorted_tables:
                if table.name not in sqlite_tables:
                    continue
                sq_count = int(sq.execute(f'SELECT COUNT(*) FROM "{table.name}"').fetchone()[0])
                pg_count = int((await conn.execute(text(f'SELECT COUNT(*) FROM "{table.name}"'))).scalar_one())
                status = "OK" if sq_count == pg_count else "MISMATCH"
                if sq_count != pg_count:
                    mismatches += 1
                print(f"[verify] {table.name}: sqlite={sq_count} pg={pg_count} [{status}]")

        return 1 if mismatches else 0
    finally:
        sq.close()
        await pg_db.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Migrate fl-api SQLite DB to PostgreSQL")
    parser.add_argument("--sqlite", required=True, help="Path to source SQLite database file")
    parser.add_argument("--pg", default=os.environ.get("DATABASE_URL", ""), help="Target postgresql+asyncpg URL")
    parser.add_argument("--batch-size", type=int, default=2000)
    parser.add_argument("--truncate", action="store_true", help="Truncate non-empty target tables before copy")
    args = parser.parse_args()
    if not args.pg:
        print("[migrate] --pg or DATABASE_URL is required", file=sys.stderr)
        sys.exit(1)
    code = asyncio.run(migrate(Path(args.sqlite), args.pg, batch_size=args.batch_size, truncate=args.truncate))
    sys.exit(code)


if __name__ == "__main__":
    main()
