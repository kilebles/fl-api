import asyncio
import json

from sqlalchemy import inspect, text
from sqlalchemy.pool import NullPool

from src.core.db import Database
from src.jobs.repository import JobRecord, JobRepository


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


# the `jobs` table as the server has it: the big `rows` JSON in the middle, columns added later after it
OLD_JOBS = """
CREATE TABLE jobs (
    id VARCHAR(32) NOT NULL, title VARCHAR(200), project_id VARCHAR(32), mode VARCHAR(16) NOT NULL,
    strategy VARCHAR(16) NOT NULL, state VARCHAR(16) NOT NULL, message TEXT, rows JSON NOT NULL, total INTEGER NOT NULL,
    video_model_key VARCHAR(100), avatar_key VARCHAR(300), static_image_key VARCHAR(300), pass_num INTEGER NOT NULL,
    created_at DATETIME NOT NULL, started_at DATETIME, finished_at DATETIME, user_id VARCHAR(32), avatar_keys JSON,
    duration INTEGER, aspect_ratio VARCHAR(16), end_image_key VARCHAR(300), PRIMARY KEY (id)
)"""


async def _columns(db: Database, table: str = "jobs") -> list[str]:
    async with db.engine.connect() as conn:
        return await conn.run_sync(lambda c: [col["name"] for col in inspect(c).get_columns(table)])


async def _old_layout(url: str, jobs: int = 3) -> None:
    """A database made by the current code, with `jobs` rebuilt the old way and filled."""
    db = Database(url)
    await db.init()
    async with db.engine.begin() as conn:
        await conn.execute(text("DROP TABLE jobs"))
        await conn.execute(text(OLD_JOBS))
        for column in ("created_at", "user_id", "state", "project_id"):
            await conn.execute(text(f"CREATE INDEX ix_jobs_{column} ON jobs ({column})"))
        for i in range(jobs):
            rows = [{"name": f"{i}.{n}", "prompt": "legion " * 400} for n in range(40)]  # ~100 KB: overflow pages
            await conn.execute(
                text(
                    "INSERT INTO jobs (id, title, mode, strategy, state, rows, total, pass_num, created_at, user_id) "
                    "VALUES (:id, :title, 't2v', 'parallel', 'done', :rows, 40, 1, :created, 'u1')"
                ),
                {"id": f"job{i}", "title": f"rome {i}", "rows": json.dumps(rows), "created": f"2026-11-2{i} 10:00:00"},
            )
            await conn.execute(
                text(
                    "INSERT INTO job_files (job_id, name, row, kind, key, size, created_at) "
                    "VALUES (:j, :n, :n, 'video', :k, 1, '2026-11-20 10:00:00')"
                ),
                {"j": f"job{i}", "n": f"{i}.0", "k": f"jobs/job{i}/{i}.0.mp4"},
            )
    await db.close()


async def test_big_rows_json_is_moved_to_the_end_of_an_existing_table(tmp_path):
    """24.11: the list of one user's batches read every `rows` JSON of theirs (444 MB) because the columns it needs
    lay after it — on a cold cache the site got 504. `rows` goes last; data, indexes and job_files stay."""
    url = f"sqlite+aiosqlite:///{tmp_path / 'db' / 'old.db'}"
    await _old_layout(url)
    db = Database(url)
    assert (await _columns(db)).index("rows") == 7
    await db.init()

    names = await _columns(db)
    assert names[-1] == "rows" and "rows__tail" not in names and len(names) == 23
    async with db.session() as session:
        job = await session.get(JobRecord, "job2")
        assert job.title == "rome 2" and job.user_id == "u1" and job.total == 40 and job.pass_num == 1
        assert len(job.rows) == 40 and job.rows[39] == {"name": "2.39", "prompt": "legion " * 400}
        assert (await session.execute(text("select count(*) from jobs"))).scalar_one() == 3
        assert (await session.execute(text("select count(*) from job_files"))).scalar_one() == 3
    async with db.engine.connect() as conn:
        indexes = await conn.run_sync(lambda c: {i["name"] for i in inspect(c).get_indexes("jobs")})
        plan = (await conn.execute(text("explain query plan select id, created_at from jobs order by created_at desc"))).all()
    assert {"ix_jobs_created_at", "ix_jobs_user_id", "ix_jobs_state", "ix_jobs_project_id"} <= indexes
    assert "ix_jobs_created_at" in str(plan)
    recent = await JobRepository(db).recent(10, user_id="u1")
    assert [r.id for r in recent] == ["job2", "job1", "job0"]
    await db.close()

    again = Database(url)  # a second start changes nothing
    await again.init()
    assert await _columns(again) == names
    await again.close()


async def test_interrupted_move_of_rows_is_finished_on_the_next_start(tmp_path):
    url = f"sqlite+aiosqlite:///{tmp_path / 'db' / 'half.db'}"
    await _old_layout(url, jobs=2)
    db = Database(url)
    async with db.engine.begin() as conn:  # the spare column is committed on its own; the copy was cut off
        await conn.execute(text('ALTER TABLE jobs ADD COLUMN "rows__tail" JSON'))
    assert (await _columns(db))[-1] == "rows__tail"
    await db.init()
    names = await _columns(db)
    assert names[-1] == "rows" and "rows__tail" not in names
    async with db.session() as session:
        assert len((await session.get(JobRecord, "job1")).rows) == 40
    await db.close()


async def test_new_database_has_rows_last_and_a_later_column_moves_it_again(tmp_path):
    url = f"sqlite+aiosqlite:///{tmp_path / 'db' / 'new.db'}"
    db = Database(url)
    await db.init()
    assert (await _columns(db))[-1] == "rows"
    async with db.engine.begin() as conn:  # as `_add_missing_columns` would for a column added to the model later
        await conn.execute(text("ALTER TABLE jobs ADD COLUMN later_added VARCHAR(16)"))
    await db.close()
    again = Database(url)
    await again.init()
    names = await _columns(again)
    assert names[-1] == "rows" and names[-2] == "later_added"
    await again.close()


async def test_failed_move_leaves_the_table_as_it_was(tmp_path):
    url = f"sqlite+aiosqlite:///{tmp_path / 'db' / 'stuck.db'}"
    await _old_layout(url, jobs=2)
    db = Database(url)
    before = await _columns(db)
    async with db.engine.begin() as conn:  # a view on the column: SQLite refuses to drop it
        await conn.execute(text("CREATE VIEW job_rows AS SELECT id, rows FROM jobs"))
    await db.init()  # no error: the API starts, the list is only slower
    assert (await _columns(db))[:len(before)] == before  # columns added to the model since come after, rows stays
    async with db.session() as session:
        assert len((await session.get(JobRecord, "job0")).rows) == 40
    assert [r.id for r in await JobRepository(db).recent(10, user_id="u1")] == ["job1", "job0"]
    await db.close()
