import asyncio

from sqlalchemy import inspect, text
from sqlalchemy.pool import NullPool

import src.jobs.repository  # noqa: F401 — registers the jobs tables on Base
from src.core.db import Database


async def test_file_sqlite_opens_a_connection_per_session(tmp_path):
    db = Database(f"sqlite+aiosqlite:///{tmp_path / 'db' / 'a.db'}")
    await db.init()
    assert isinstance(db.engine.pool, NullPool)

    async def hold() -> int:
        async with db.session() as session:
            value = (await session.execute(text("select 1"))).scalar_one()
            await asyncio.sleep(0.2)
            return value

    # more sessions at once than the old pool (5 + 10) — none waits for a free connection
    assert await asyncio.wait_for(asyncio.gather(*(hold() for _ in range(40))), 10) == [1] * 40
    await db.close()

    memory = Database("sqlite+aiosqlite:///:memory:")
    assert not isinstance(memory.engine.pool, NullPool)
    await memory.close()


async def test_missing_index_is_added_to_an_existing_table(tmp_path):
    url = f"sqlite+aiosqlite:///{tmp_path / 'db' / 'b.db'}"
    db = Database(url)
    await db.init()
    async with db.engine.begin() as conn:
        await conn.execute(text("DROP INDEX ix_jobs_created_at"))
    await db.close()

    again = Database(url)
    await again.init()
    async with again.engine.connect() as conn:
        names = await conn.run_sync(lambda c: {i["name"] for i in inspect(c).get_indexes("jobs")})
    assert "ix_jobs_created_at" in names
    await again.close()
