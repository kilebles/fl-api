from pathlib import Path

import pytest
from openpyxl import Workbook
from pydantic import ValidationError

from src.accounts.repository import AccountRepository
from src.core.settings import Settings
from src.engine import scheduler
from src.jobs.excel import load_rows
from src.jobs.models import JobRequest, JobRow, JobSpec, JobState, JobStatus
from src.jobs.modes import MODES, Mode, current_video_model
from src.jobs.runner import JobRunner
from src.jobs.storage import JobOutput
from src.storage.objects import LocalObjectStore
from tests.fakes import FakeSession


@pytest.fixture(autouse=True)
def fast_polling(monkeypatch):
    monkeypatch.setattr(scheduler, "PICK_POLL_INTERVAL", 0.05)
    monkeypatch.setattr(scheduler, "INTER_GENERATION_PAUSE", (0.0, 0.0))


def _xlsx(path: Path, header: list[str], rows: list[list]) -> Path:
    wb = Workbook()
    ws = wb.active
    ws.append(header)
    for row in rows:
        ws.append(row)
    wb.save(path)
    return path


def test_excel_columns_per_mode(tmp_path: Path):
    t2v = _xlsx(tmp_path / "t.xlsx", ["number", "prompt"], [[1, "a"], [2, None], [None, "x"]])
    i2v = _xlsx(tmp_path / "i.xlsx", ["number", "img_prompt", "vid_prompt"], [[1, "img", "vid"]])

    assert load_rows(t2v, Mode.T2V) == [JobRow(name="1", prompt="a")]
    assert load_rows(t2v, Mode.IMG) == [JobRow(name="1", image_prompt="a")]
    assert load_rows(i2v, Mode.I2V) == [JobRow(name="1", prompt="vid", image_prompt="img")]
    with pytest.raises(ValueError):
        load_rows(t2v, Mode.I2V)


def test_spec_validation(tmp_path: Path):
    rows = [JobRow(name="1", prompt="v")]
    with pytest.raises(ValidationError, match="image prompt"):
        JobSpec(mode=Mode.I2V, rows=rows, output_dir=tmp_path)
    with pytest.raises(ValidationError, match="avatar"):
        JobSpec(mode=Mode.I2I2V, rows=[JobRow(name="1", prompt="v", image_prompt="i")], output_dir=tmp_path)
    with pytest.raises(ValidationError, match="row names"):
        JobSpec(mode=Mode.T2V, rows=[JobRow(name="../x", prompt="v")], output_dir=tmp_path)
    static = tmp_path / "s.jpg"
    static.write_bytes(b"x")
    assert JobSpec(mode=Mode.I2V, rows=rows, output_dir=tmp_path, static_image=static)


def test_static_image_items_point_to_the_picture(tmp_path: Path):
    static = tmp_path / "s.jpg"
    static.write_bytes(b"x")
    spec = JobSpec(mode=Mode.I2V, rows=[JobRow(name="1", prompt="v")], output_dir=tmp_path / "out", static_image=static)

    [item] = JobOutput(spec).work_items(spec.rows)

    assert item.image_path == static and item.image_prompt is None and not item.needs_image


def test_repository_proxies(tmp_path: Path):
    repo = AccountRepository(tmp_path)
    acc = repo.create("123")
    added, rejected = repo.add_proxies(acc.name, ["1.2.3.4:80:u:p", "bad"])
    (acc.directory / "dead_proxies.txt").write_text("1.2.3.4:80")

    assert acc.name == "account_1" and repo.create("456").name == "account_2"
    assert [p.key for p in added] == ["1.2.3.4:80"] and rejected == ["bad"]
    assert repo.get(acc.name).proxies[0].url == "http://u:p@1.2.3.4:80"
    repo.revive_proxy(acc.name, "1.2.3.4:80")
    assert repo.dead_proxies(acc.name) == set()


def _runner_with(tmp_path: Path, monkeypatch, sessions: list[FakeSession]) -> JobRunner:
    repo = AccountRepository(tmp_path / "accounts")
    repo.create("1")
    runner = JobRunner(Settings(_env_file=None), repo)
    monkeypatch.setattr(runner, "_make_sessions", lambda accounts, strategy: sessions)
    return runner


async def test_runner_completes_and_resumes(tmp_path: Path, monkeypatch):
    session = FakeSession("a", tmp_path / "tmp")
    runner = _runner_with(tmp_path, monkeypatch, [session])
    spec = JobSpec(mode=Mode.FLASH_T2V, rows=[JobRow(name=str(i), prompt=f"p{i}") for i in range(3)], output_dir=tmp_path / "out")

    state, progress, _ = await runner.run(spec)
    assert state is JobState.DONE and progress.videos_done == 3 and progress.remaining == 0
    assert set(session.model_keys) == {"macaron_cookie_t2v_10s"}

    state, progress, _ = await runner.run(spec)
    assert state is JobState.DONE and progress.pass_num == 0
    assert len(session.videos_made) == 3


async def test_runner_stops_when_no_account_can_progress(tmp_path: Path, monkeypatch):
    session = FakeSession("a", tmp_path / "tmp", videos=False)
    runner = _runner_with(tmp_path, monkeypatch, [session])
    spec = JobSpec(mode=Mode.T2V, rows=[JobRow(name="1", prompt="p")], output_dir=tmp_path / "out")

    state, progress, message = await runner.run(spec)

    assert state is JobState.STOPPED and progress.remaining == 1 and "no progress" in message


async def test_runner_names_why_no_browser_session_started(tmp_path: Path, monkeypatch):
    import httpx

    sessions = [FakeSession(n, tmp_path / "tmp") for n in ("a", "b")]
    req = httpx.Request("POST", "http://localhost:58888/api/profiles/start")

    async def refuse():
        raise httpx.HTTPStatusError("Octo Local API 400 on /api/profiles/start: Profile is locked",
                                    request=req, response=httpx.Response(400, request=req))

    for s in sessions:
        s.ensure_started = refuse
    runner = _runner_with(tmp_path, monkeypatch, sessions)
    spec = JobSpec(mode=Mode.T2V, rows=[JobRow(name="1", prompt="p")], output_dir=tmp_path / "out")

    state, _, message = await runner.run(spec)

    assert state is JobState.STOPPED and "no browser session started" in message
    assert "Octo Local API 400" in message and "Profile is locked" in message


async def test_f2v_chain_feeds_last_good_frame(tmp_path: Path, monkeypatch):
    from src.engine import chain

    monkeypatch.setattr(chain, "extract_last_frame", lambda video, frame: frame.write_text(video.name))
    session = FakeSession("a", tmp_path / "tmp", filtered={"p1"})
    runner = _runner_with(tmp_path, monkeypatch, [session])
    spec = JobSpec(mode=Mode.F2V, rows=[JobRow(name=f"c{i}", prompt=f"p{i}") for i in range(3)], output_dir=tmp_path / "out")

    state, progress, _ = await runner.run(spec)

    assert state is JobState.DONE and progress.videos_done == 2 and progress.skipped == 1
    assert session.sources[0] is None
    assert session.sources[1] == tmp_path / "out" / "frames" / "c0.jpg"
    assert session.model_keys[0] == "macaron_cookie_t2v_10s" and session.model_keys[1] is None


async def _queue(tmp_path: Path, runner: JobRunner):
    from src.core.db import Database
    from src.jobs.queue import JobQueue
    from src.jobs.repository import JobRepository

    db = Database(f"sqlite+aiosqlite:///{tmp_path / 'db' / 'jobs.db'}")
    await db.init()
    repo = JobRepository(db)
    repo.close = db.close
    store = LocalObjectStore(Settings(_env_file=None, storage_dir=tmp_path / "bucket"))
    return JobQueue(runner, repo, store, tmp_path / "work"), repo, store


def _keys(store: LocalObjectStore) -> set[str]:
    return {p.relative_to(store.root).as_posix() for p in store.root.rglob("*") if p.is_file()}


async def _until_finished(queue, job_id: str) -> JobStatus:
    import asyncio

    for _ in range(200):
        status = await queue.get(job_id)
        if status.state.finished:
            return status
        await asyncio.sleep(0.02)
    raise AssertionError(f"job {job_id} did not finish: {status}")


async def test_queue_runs_stores_results_and_cancels(tmp_path: Path, monkeypatch):
    session = FakeSession("a", tmp_path / "tmp")
    queue, repo, store = await _queue(tmp_path, _runner_with(tmp_path, monkeypatch, [session]))
    await queue.start()
    rows = [JobRow(name="1", prompt="p", image_prompt="i")]
    first = await queue.submit(JobRequest(mode=Mode.I2V, rows=rows))
    second = await queue.submit(JobRequest(mode=Mode.T2V, rows=[JobRow(name="1", prompt="p")]))
    assert await queue.cancel(second.id)

    status = await _until_finished(queue, first.id)
    await queue.stop()

    assert status.state is JobState.DONE and status.progress.images_done == 1 and status.progress.videos_done == 1
    assert (await queue.get(second.id)).state is JobState.CANCELLED
    assert _keys(store) == {
        f"jobs/{first.id}/1.jpg",
        f"jobs/{first.id}/1.mp4",
        f"jobs/{first.id}/meta.json",
        f"jobs/{second.id}/meta.json",
    }
    assert not (tmp_path / "work" / first.id).exists()
    await repo.close()


async def test_retry_restores_images_and_runs_only_missing_rows(tmp_path: Path, monkeypatch):
    import asyncio

    session = FakeSession("a", tmp_path / "tmp", videos=False)
    runner = _runner_with(tmp_path, monkeypatch, [session])
    queue, repo, _ = await _queue(tmp_path, runner)
    await queue.start()
    rows = [JobRow(name=str(i), prompt=f"p{i}", image_prompt=f"i{i}") for i in range(2)]
    job = await queue.submit(JobRequest(mode=Mode.I2V, rows=rows))
    for _ in range(200):
        if len(session.images_made) == 2:
            break
        await asyncio.sleep(0.02)
    assert await queue.cancel(job.id)

    status = await _until_finished(queue, job.id)
    assert status.state is JobState.CANCELLED and status.progress.images_done == 2 and status.progress.videos_done == 0
    assert not (tmp_path / "work" / job.id).exists()

    session._videos = True
    assert await queue.retry(job.id)
    status = await _until_finished(queue, job.id)
    await queue.stop()

    assert status.state is JobState.DONE and status.progress.videos_done == 2
    assert session.images_made == ["i0", "i1"]
    assert sorted(p.name for p in session.sources) == ["0.jpg", "1.jpg"]
    await repo.close()


async def test_queue_requeues_job_interrupted_by_stop(tmp_path: Path, monkeypatch):
    import asyncio

    session = FakeSession("a", tmp_path / "tmp")
    runner = _runner_with(tmp_path, monkeypatch, [session])
    started = asyncio.Event()

    async def slow_run(spec, on_progress=None, output=None):
        started.set()
        await asyncio.sleep(60)

    monkeypatch.setattr(runner, "run", slow_run)
    queue, repo, _ = await _queue(tmp_path, runner)
    await queue.start()
    job = await queue.submit(JobRequest(mode=Mode.T2V, rows=[JobRow(name="1", prompt="p")]))
    await asyncio.wait_for(started.wait(), 2)
    await queue.stop()

    assert (await queue.get(job.id)).state is JobState.QUEUED
    await repo.close()


def test_api_flow(tmp_path: Path, monkeypatch):
    import time

    from fastapi.testclient import TestClient

    from src.api.app import create_app

    settings = Settings(
        _env_file=None,
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'db' / 'jobs.db'}",
        work_dir=tmp_path / "work",
        api_token="secret",
        storage_dir=tmp_path / "bucket",
    )
    store = LocalObjectStore(settings)
    runner = _runner_with(tmp_path, monkeypatch, [FakeSession("a", tmp_path / "tmp")])
    auth = {"Authorization": "Bearer secret"}

    with TestClient(create_app(settings, objects=store, runner=runner)) as client:
        assert client.get("/api/jobs").status_code == 401
        assert {m["id"] for m in client.get("/api/modes", headers=auth).json()} == set(Mode)

        upload = client.post("/api/uploads", headers=auth, files={"file": ("face.png", b"png")}).json()
        bad = client.post("/api/jobs", headers=auth, json={"mode": "i2i2v", "rows": [{"name": "1", "prompt": "p", "image_prompt": "i"}]})
        assert bad.status_code == 422

        job = client.post(
            "/api/jobs",
            headers=auth,
            json={"mode": "i2i2v", "title": "test", "avatar": upload["key"], "rows": [{"name": "1", "prompt": "p", "image_prompt": "i"}]},
        ).json()
        for _ in range(200):
            detail = client.get(f"/api/jobs/{job['id']}", headers=auth).json()
            if detail["state"] == "done":
                break
            time.sleep(0.02)

        assert detail["state"] == "done" and detail["rows"][0]["name"] == "1"
        files = client.get(f"/api/jobs/{job['id']}/files", headers=auth).json()
        assert {f["name"] for f in files} == {"1.jpg", "1.mp4"}
        video = next(f for f in files if f["name"] == "1.mp4")
        assert video["url"] == f"http://127.0.0.1:8000/files/jobs/{job['id']}/1.mp4"
        path = video["url"].removeprefix("http://127.0.0.1:8000")
        assert client.get(path, headers={"Range": "bytes=0-1"}).status_code == 206
        assert "attachment" in client.get(video["download_url"].removeprefix("http://127.0.0.1:8000")).headers["content-disposition"]
        assert client.get("/files/../pyproject.toml").status_code == 404
        assert client.post(f"/api/jobs/{job['id']}/retry", headers=auth).status_code == 409
        assert client.delete(f"/api/jobs/{job['id']}", headers=auth).status_code == 204
        assert client.get(f"/api/jobs/{job['id']}", headers=auth).status_code == 404
        assert not any(k.startswith("jobs/") for k in _keys(store))


async def test_runner_waits_while_an_account_is_on_the_image_quota(tmp_path: Path, monkeypatch):
    from src.dolphin import cooldowns
    from src.jobs import runner as runner_module

    session = FakeSession("a", tmp_path / "tmp", videos=False, images=False)
    runner = _runner_with(tmp_path, monkeypatch, [session])
    monkeypatch.setattr(runner_module, "IMAGE_QUOTA_WAIT", 0.01)
    monkeypatch.setattr(cooldowns, "_IMAGE_COOLDOWN_HITS", {"1": 1})
    monkeypatch.setattr(cooldowns, "_IMAGE_COOLDOWNS", {})
    messages = []

    async def on_progress(state, progress, message):
        if state is JobState.WAITING:
            messages.append(message)
            session._images = True
            cooldowns.reset_image_cooldown("1")

    spec = JobSpec(mode=Mode.IMG, rows=[JobRow(name="1", image_prompt="i")], output_dir=tmp_path / "out")
    state, progress, _ = await runner.run(spec, on_progress)

    assert state is JobState.DONE and progress.images_done == 1
    assert len(messages) == 1 and "image quota" in messages[0]


async def test_result_sync_uploads_a_regenerated_image_again(tmp_path: Path):
    from src.jobs.sync import ResultSync

    import os

    from src.core.db import Database
    from src.jobs.repository import JobRepository

    db = Database(f"sqlite+aiosqlite:///{tmp_path / 'db' / 'j.db'}")
    await db.init()
    repo = JobRepository(db)
    store = LocalObjectStore(Settings(_env_file=None, storage_dir=tmp_path / "bucket"))
    await repo.create("job1", JobRequest(mode=Mode.I2V, rows=[JobRow(name="1", prompt="p", image_prompt="i")]))
    spec = JobSpec(mode=Mode.I2V, rows=[JobRow(name="1", prompt="p", image_prompt="i")], output_dir=tmp_path / "out")
    spec.output_dir.mkdir()
    output = JobOutput(spec)
    sync = ResultSync("job1", output, store, repo)

    (spec.output_dir / "1.jpg").write_text("first")
    await sync.sync()
    (spec.output_dir / "1.jpg").write_text("second")
    os.utime(spec.output_dir / "1.jpg", ns=(1, 10**18))
    await sync.sync()
    await sync.close()

    assert (store.root / "jobs/job1/1.jpg").read_text() == "second"
    assert [f.name for f in await repo.files("job1")] == ["1.jpg"]
    await db.close()


async def test_sync_from_store_restores_meta_and_user_id(tmp_path: Path, monkeypatch):
    from src.core.db import Database
    from src.jobs.repository import JobRepository

    session = FakeSession("a", tmp_path / "tmp")
    queue, repo, store = await _queue(tmp_path, _runner_with(tmp_path, monkeypatch, [session]))
    await queue.start()
    rows = [JobRow(name="1", prompt="p1", image_prompt="i1")]
    submitted = await queue.submit(JobRequest(mode=Mode.I2V, title="My Batch", rows=rows), user_id="user_abc")
    await _until_finished(queue, submitted.id)
    await queue.stop()
    await repo.close()

    fresh_db = Database(f"sqlite+aiosqlite:///{tmp_path / 'db2' / 'jobs.db'}")
    await fresh_db.init()
    fresh_repo = JobRepository(fresh_db)
    restored = await fresh_repo.sync_from_store(store)
    assert restored == 1
    rec = await fresh_repo.get(submitted.id)
    assert rec is not None
    assert rec.user_id == "user_abc"
    assert rec.title == "My Batch"
    assert len(await fresh_repo.recent(user_id="user_abc")) == 1
    assert len(await fresh_repo.recent(user_id="other_user")) == 0
    await fresh_db.close()


async def test_sync_from_store_on_known_jobs_adds_only_new_files(tmp_path: Path):
    from src.core.db import Database
    from src.jobs.repository import JobRepository

    db = Database(f"sqlite+aiosqlite:///{tmp_path / 'db' / 'j.db'}")
    await db.init()
    repo = JobRepository(db)
    store = LocalObjectStore(Settings(_env_file=None, storage_dir=tmp_path / "bucket"))
    rows = [JobRow(name=str(i), prompt=f"p{i}", image_prompt=f"i{i}") for i in (1, 2, 3)]
    await repo.create("full", JobRequest(mode=Mode.I2V, rows=rows))
    await repo.create("part", JobRequest(mode=Mode.I2V, rows=rows))
    for name in ("1.jpg", "1.mp4", "2.jpg", "2.mp4", "3.skip"):
        await store.put(b"x", f"jobs/full/{name}", name)
    await store.put(b"x", "jobs/part/1.jpg", "1.jpg")

    assert await repo.sync_from_store(store) == 0
    assert len(await repo.files("full")) == 5
    full = await repo.status(await repo.get("full"))
    assert full.state is JobState.DONE and full.progress.skipped == 1

    await store.put(b"x", "jobs/part/4.jpg", "4.jpg")
    assert await repo.sync_from_store(store) == 0
    part = await repo.get("part")
    assert [r.name for r in part.job_rows] == ["1", "2", "3", "4"] and part.total == 4
    assert sorted(f.name for f in await repo.files("part")) == ["1.jpg", "4.jpg"]
    assert len(await repo.files("full")) == 5
    await db.close()


def test_dolphin_local_api_auto_recovers_on_connect_error(monkeypatch):
    import subprocess
    import httpx
    from src.dolphin import local_api as la

    monkeypatch.setattr(la.time, "sleep", lambda _: None)
    commands: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        commands.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(la.subprocess, "run", fake_run)

    post_calls = 0

    def fake_post(url, **kwargs):
        nonlocal post_calls
        post_calls += 1
        if post_calls <= 2:
            raise httpx.ConnectError("refused")
        return httpx.Response(
            200,
            json={"automation": {"port": 9222, "wsEndpoint": "/devtools/browser/abc"}},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(la.httpx, "post", fake_post)
    monkeypatch.setattr(
        la.httpx,
        "get",
        lambda url, **kwargs: httpx.Response(200, json=[], request=httpx.Request("GET", url)),
    )

    api = la.DolphinLocalApi("http://localhost:3001", auto_recover=True, recover_timeout=5.0)
    ws = api.start("782331246")
    assert ws == "ws://127.0.0.1:9222/devtools/browser/abc"
    assert post_calls == 3
    assert ["schtasks", "/Run", "/TN", "start-dolphin-anty"] in commands
    assert ["taskkill", "/F", "/IM", "anty.exe"] not in commands


def test_dolphin_local_api_restarts_on_409_conflict(monkeypatch):
    import httpx
    from src.dolphin import local_api as la

    monkeypatch.setattr(la.time, "sleep", lambda _: None)
    post_calls = 0
    stopped: list[str] = []

    def fake_post(url, **kwargs):
        nonlocal post_calls
        post_calls += 1
        if post_calls == 1:
            return httpx.Response(409, json={"error": "Conflict"}, request=httpx.Request("POST", url))
        return httpx.Response(
            200,
            json={"automation": {"port": 9333, "wsEndpoint": "/devtools/browser/xyz"}},
            request=httpx.Request("POST", url),
        )

    def fake_get(url, **kwargs):
        stopped.append(url)
        return httpx.Response(200, json={"success": True}, request=httpx.Request("GET", url))

    monkeypatch.setattr(la.httpx, "post", fake_post)
    monkeypatch.setattr(la.httpx, "get", fake_get)

    api = la.DolphinLocalApi("http://localhost:3001", auto_recover=False)
    ws = api.start("782332520")
    assert ws == "ws://127.0.0.1:9333/devtools/browser/xyz"
    assert post_calls == 2
    assert stopped == ["http://localhost:3001/v1.0/browser_profiles/782332520/stop"]


def test_dolphin_local_api_relogins_on_token_refresh_500(monkeypatch):
    import httpx
    from src.dolphin import local_api as la

    monkeypatch.setattr(la.time, "sleep", lambda _: None)
    calls: list[tuple[str, dict | None]] = []
    logged_in = False

    def fake_post(url, **kwargs):
        nonlocal logged_in
        calls.append((url, kwargs.get("json")))
        if url.endswith("/v1.0/auth/login-with-token"):
            logged_in = True
            return httpx.Response(200, json={"success": True}, request=httpx.Request("POST", url))
        if not logged_in:
            return httpx.Response(
                500,
                json={"success": False, "error": "Token refresh timeout after 30 seconds"},
                request=httpx.Request("POST", url),
            )
        return httpx.Response(
            200,
            json={"automation": {"port": 9444, "wsEndpoint": "/devtools/browser/reauthed"}},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(la.httpx, "post", fake_post)

    api = la.DolphinLocalApi("http://localhost:3001", anty_token="jwt-secret", auto_recover=False)
    ws = api.start("782331246")
    assert ws == "ws://127.0.0.1:9444/devtools/browser/reauthed"
    assert [u for u, _ in calls] == [
        "http://localhost:3001/v1.0/browser_profiles/782331246/start",
        "http://localhost:3001/v1.0/auth/login-with-token",
        "http://localhost:3001/v1.0/browser_profiles/782331246/start",
    ]


def test_octo_browser_adapter_and_account_selection(tmp_path: Path, monkeypatch):
    import httpx
    from src.dolphin import octo_api as oa

    monkeypatch.setattr(oa.time, "sleep", lambda _: None)
    acc1 = tmp_path / "accounts" / "account_1"
    acc2 = tmp_path / "accounts" / "account_2"
    acc1.mkdir(parents=True)
    acc2.mkdir(parents=True)
    (acc1 / "dolphin_id.txt").write_text("782331246\n")
    (acc1 / "octo_uuid.txt").write_text("2bbfd1dbaf3349cf979787f15a9e413d\n")
    (acc2 / "dolphin_id.txt").write_text("782332520\n")

    repo = AccountRepository(tmp_path / "accounts")
    dolphin_active = repo.active(provider="dolphin")
    octo_active = repo.active(provider="octo")
    assert [a.dolphin_id for a in dolphin_active] == ["782331246", "782332520"]
    assert [(a.name, a.dolphin_id) for a in octo_active] == [("account_1", "2bbfd1dbaf3349cf979787f15a9e413d")]

    posts: list[tuple[str, dict | None]] = []

    def fake_post(url, **kwargs):
        posts.append((url, kwargs.get("json")))
        if len(posts) == 1:
            return httpx.Response(400, json={"error": "Profile already started"}, request=httpx.Request("POST", url))
        if url.endswith("/api/profiles/force_stop"):
            return httpx.Response(200, json={"msg": "ok"}, request=httpx.Request("POST", url))
        return httpx.Response(
            200,
            json={"ws_endpoint": "ws://127.0.0.1:55834/devtools/browser/octo-1"},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(oa.httpx, "post", fake_post)
    local = oa.OctoLocalApi("http://localhost:58888", auto_recover=False)
    ws = local.start("2bbfd1dbaf3349cf979787f15a9e413d")
    assert ws == "ws://127.0.0.1:55834/devtools/browser/octo-1"
    assert [u for u, _ in posts] == [
        "http://localhost:58888/api/profiles/start",
        "http://localhost:58888/api/profiles/force_stop",
        "http://localhost:58888/api/profiles/start",
    ]

    s = Settings(_env_file=None, accounts_enabled="account_1, account_2", browser_provider="octo")
    assert s.accounts_enabled == ["account_1", "account_2"]
    assert s.browser_provider == "octo"


def test_octo_start_failure_carries_octo_reason(monkeypatch):
    import httpx
    import pytest
    from src.dolphin import octo_api as oa

    monkeypatch.setattr(oa.time, "sleep", lambda _: None)

    def fake_post(url, **kwargs):
        return httpx.Response(400, json={"msg": "Subscription limit of running profiles reached", "error_code": 14},
                              request=httpx.Request("POST", url))

    monkeypatch.setattr(oa.httpx, "post", fake_post)
    local = oa.OctoLocalApi("http://localhost:58888", auto_recover=False)
    with pytest.raises(httpx.HTTPStatusError) as err:
        local.start("2bbfd1dbaf3349cf979787f15a9e413d")
    assert "400" in str(err.value) and "limit of running profiles" in str(err.value) and "error_code=14" in str(err.value)
    plain = httpx.Response(400, text="  bad\n request  ", request=httpx.Request("POST", "http://x"))
    assert oa.octo_error_text(plain) == "bad request"
    assert oa.octo_error_text(httpx.Response(400, request=httpx.Request("POST", "http://x"))) == "(empty body)"


def test_octo_proxy_cache_free_stop_and_cloud_unlock(monkeypatch):
    import httpx
    from src.accounts.proxy import ProxyInfo
    from src.dolphin import octo_api as oa

    monkeypatch.setattr(oa.time, "sleep", lambda _: None)
    cloud_calls: list[tuple[str, str]] = []

    def fake_request(method, url, **kwargs):
        cloud_calls.append((method, url))
        if method == "GET":
            return httpx.Response(
                200,
                json={"data": {"proxy": {"type": "http", "host": "1.2.3.4", "port": 12323, "login": "u", "password": "p"}}},
                request=httpx.Request(method, url),
            )
        return httpx.Response(200, json={"success": True}, request=httpx.Request(method, url))

    monkeypatch.setattr(oa.httpx, "request", fake_request)
    pub = oa.OctoPublicApi("octo-token")
    same_proxy = ProxyInfo(host="1.2.3.4", port=12323, user="u", password="p", type="http")
    new_proxy = ProxyInfo(host="5.6.7.8", port=12323, user="u", password="p", type="http")

    # Already matches cloud -> 1 GET, 0 PATCH
    pub.set_profile_proxy("uuid-1", same_proxy)
    pub.set_profile_proxy("uuid-1", same_proxy)
    assert cloud_calls == [("GET", f"{oa.OCTO_PUBLIC_API_BASE}/profiles/uuid-1")]

    # Changed -> 1 PATCH, then cached -> 0 extra calls
    pub.set_profile_proxy("uuid-1", new_proxy)
    pub.set_profile_proxy("uuid-1", new_proxy)
    assert len(cloud_calls) == 2 and cloud_calls[1][0] == "PATCH"

    # stop() skips POST when /api/profiles/active reports profile is not running
    local_posts: list[str] = []
    monkeypatch.setattr(
        oa.httpx,
        "get",
        lambda url, **kwargs: httpx.Response(200, json=[], request=httpx.Request("GET", url)),
    )
    monkeypatch.setattr(
        oa.httpx,
        "post",
        lambda url, **kwargs: (
            local_posts.append(url)
            or httpx.Response(200, json={"ws_endpoint": "ws://127.0.0.1:9999/devtools/browser/1"}, request=httpx.Request("POST", url))
        ),
    )
    local = oa.OctoLocalApi("http://localhost:58888", octo_api_token="octo-token", public_api=pub, auto_recover=False)
    local.stop("uuid-1")
    assert local_posts == []

    # Cloud force-stop fallback when local force_stop still returns already started
    attempt = 0

    def locked_post(url, **kwargs):
        nonlocal attempt
        local_posts.append(url)
        if url.endswith("/api/profiles/start"):
            attempt += 1
            if attempt <= 2:
                return httpx.Response(400, json={"error": "Profile already started"}, request=httpx.Request("POST", url))
            return httpx.Response(200, json={"ws_endpoint": "ws://127.0.0.1:9999/devtools/browser/unlocked"}, request=httpx.Request("POST", url))
        return httpx.Response(200, json={"msg": "ok"}, request=httpx.Request("POST", url))

    monkeypatch.setattr(oa.httpx, "post", locked_post)
    assert local.start("uuid-1") == "ws://127.0.0.1:9999/devtools/browser/unlocked"
    assert ("POST", f"{oa.OCTO_PUBLIC_API_BASE}/profiles/uuid-1/force_stop") in cloud_calls


def test_totp_generation_and_account_secret_parsing(tmp_path: Path):
    from src.accounts.account import AccountInfo
    from src.flow.browser.recaptcha import generate_totp

    acc_dir = tmp_path / "account_6"
    acc_dir.mkdir()
    (acc_dir / "credentials.txt").write_text(
        "bon0650567736@gmail.com\nEvuilk%8989\nhttps://2fa.fb.tools/7PHNUT335HOLZDQ2AUR4PP2NOOPZ2RIM\n"
    )
    acc = AccountInfo.load(acc_dir)
    assert acc.local_credentials() == ("bon0650567736@gmail.com", "Evuilk%8989")
    assert acc.local_totp_secret() == "7PHNUT335HOLZDQ2AUR4PP2NOOPZ2RIM"

    code = generate_totp("fj4o yn6w w5qj luaf 44i4 oycc og6e ml5m", timestamp=1_700_000_000)
    assert len(code) == 6 and code.isdigit()
    assert code == generate_totp("FJ4OYN6WW5QJLUAf44I4OYCCOG6EML5M", timestamp=1_700_000_005)


async def test_worker_sleeps_through_temporary_cooldown_and_watchdog_cancels_inflight(tmp_path: Path, monkeypatch):
    import asyncio
    from src.core.errors import RateLimitError
    from src.engine.scheduler import BatchOptions, BatchScheduler, WorkItem

    session = FakeSession("a", tmp_path / "tmp")
    hit_once = False

    orig_submit = session.submit_video

    async def flaky_submit(index, prompt, image=None, frame=None, model_key=None):
        nonlocal hit_once
        if not hit_once:
            hit_once = True
            session.on_cooldown = True
            session.cooldown_remaining = 0.08

            async def expire():
                await asyncio.sleep(0.06)
                session.on_cooldown = False
                session.cooldown_remaining = 0.0

            asyncio.create_task(expire())
            raise RateLimitError("temporary 5m cooldown")
        return await orig_submit(index, prompt, image=image, frame=frame, model_key=model_key)

    session.submit_video = flaky_submit
    stats = await BatchScheduler([session], BatchOptions(output_dir=tmp_path / "out")).run(
        [WorkItem(index=0, name="1", video_prompt="p1"), WorkItem(index=1, name="2", video_prompt="p2")]
    )
    assert stats.done == 2

    # Watchdog cancels stuck inflight poll instead of deadlocking
    monkeypatch.setattr(scheduler, "WATCHDOG_STALL_TIMEOUT", 0.05)
    hung_session = FakeSession("hung", tmp_path / "tmp2")

    async def hang_forever(index, submitted):
        await asyncio.sleep(3600)

    hung_session.finish_video = hang_forever
    stalled_stats = await asyncio.wait_for(
        BatchScheduler([hung_session], BatchOptions(output_dir=tmp_path / "out2")).run(
            [WorkItem(index=0, name="1", video_prompt="p1")]
        ),
        timeout=1.0,
    )
    assert stalled_stats.done == 0


async def test_runner_waits_and_recovers_on_octo_not_running(tmp_path: Path, monkeypatch):
    from src.dolphin.octo_api import OctoNotRunningError
    from src.jobs import runner as runner_module

    monkeypatch.setattr(runner_module, "INFRA_RETRY_WAIT", 0.01)
    session = FakeSession("a", tmp_path / "tmp")
    attempts = 0
    orig_ensure = session.ensure_started

    async def flaky_ensure():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise OctoNotRunningError("Octo restarting")
        await orig_ensure()

    session.ensure_started = flaky_ensure
    runner = _runner_with(tmp_path, monkeypatch, [session])
    states: list[JobState] = []

    async def on_progress(state, progress, message):
        states.append(state)

    spec = JobSpec(mode=Mode.T2V, rows=[JobRow(name="1", prompt="p1")], output_dir=tmp_path / "out")
    final_state, progress, _ = await runner.run(spec, on_progress=on_progress)
    assert final_state is JobState.DONE and progress.videos_done == 1
    assert JobState.WAITING in states
    assert session.started is False


async def test_max_active_browsers_caps_concurrency_and_rotates_standby(tmp_path: Path):
    import asyncio
    from src.core.errors import RateLimitError
    from src.engine.scheduler import BatchOptions, BatchScheduler, WorkItem

    sessions = [FakeSession(f"acc_{i}", tmp_path / "tmp") for i in range(5)]
    peak_open = 0

    for s in sessions:
        orig_start = s.ensure_started

        async def tracked_start(sess=s, orig=orig_start):
            nonlocal peak_open
            await orig()
            now_open = sum(1 for x in sessions if x.started)
            peak_open = max(peak_open, now_open)

        s.ensure_started = tracked_start

    # Make the first two accounts hit long cooldown after 1 video so standby accounts take over their slots
    for s in sessions[:2]:
        orig_sub = s.submit_video
        count = {"n": 0}

        async def limited_submit(index, prompt, image=None, frame=None, model_key=None, sess=s, orig=orig_sub, c=count):
            if c["n"] >= 1:
                sess.on_cooldown = True
                sess.cooldown_remaining = 7200.0
                raise RateLimitError("daily quota")
            c["n"] += 1
            await asyncio.sleep(0.02)
            return await orig(index, prompt, image=image, frame=frame, model_key=model_key)

        s.submit_video = limited_submit

    items = [WorkItem(index=i, name=str(i), video_prompt=f"p{i}") for i in range(6)]
    stats = await BatchScheduler(
        sessions,
        BatchOptions(output_dir=tmp_path / "out", max_active_browsers=2),
    ).run(items)

    assert stats.done == 6
    assert peak_open <= 2
    assert sum(1 for x in sessions if x.started) == 0


async def test_duration_and_aspect_ratio_routing_and_validation(tmp_path: Path, monkeypatch):
    from src.engine import chain

    monkeypatch.setattr(chain, "extract_last_frame", lambda video, frame: frame.write_text(video.name))

    # Validation: t2v rejects 10s, img rejects duration, video modes reject 1:1
    with pytest.raises(ValidationError, match="supports durations"):
        JobRequest(mode=Mode.T2V, duration=10, rows=[JobRow(name="1", prompt="p")])
    with pytest.raises(ValidationError, match="does not take a video duration"):
        JobRequest(mode=Mode.IMG, duration=4, rows=[JobRow(name="1", image_prompt="i")])
    with pytest.raises(ValidationError, match="supports aspect ratios"):
        JobRequest(mode=Mode.I2V, aspect_ratio="1:1", rows=[JobRow(name="1", prompt="v", image_prompt="i")])
    assert JobRequest(mode=Mode.IMG, aspect_ratio="1:1", rows=[JobRow(name="1", image_prompt="i")]).aspect_ratio == "1:1"

    # Runner: i2v 6s + 9:16 selects start-frame 6s model and passes 9:16 to both image & video
    s_i2v = FakeSession("a", tmp_path / "tmp1")
    runner1 = _runner_with(tmp_path, monkeypatch, [s_i2v])
    spec_i2v = JobSpec(
        mode=Mode.I2V,
        duration=6,
        aspect_ratio="9:16",
        rows=[JobRow(name="1", prompt="walk", image_prompt="street")],
        output_dir=tmp_path / "out_i2v",
    )
    st1, _, _ = await runner1.run(spec_i2v)
    assert st1 is JobState.DONE
    assert s_i2v.model_keys == ["veo_3_1_i2v_s_lite_6s_low_priority"]
    assert s_i2v.image_aspect_ratios == ["9:16"]
    assert s_i2v.video_aspect_ratios == ["9:16"]

    # Runner: f2v 4s selects 4s t2v for clip 0 and 4s start-frame for clip 1
    s_f2v = FakeSession("a", tmp_path / "tmp2")
    runner2 = _runner_with(tmp_path, monkeypatch, [s_f2v])
    spec_f2v = JobSpec(
        mode=Mode.F2V,
        duration=4,
        aspect_ratio="9:16",
        rows=[JobRow(name="c0", prompt="p0"), JobRow(name="c1", prompt="p1")],
        output_dir=tmp_path / "out_f2v",
    )
    st2, _, _ = await runner2.run(spec_f2v)
    assert st2 is JobState.DONE
    assert s_f2v.model_keys == ["veo_3_1_t2v_lite_4s_low_priority", "veo_3_1_i2v_s_lite_4s_low_priority"]
    assert s_f2v.video_aspect_ratios == ["9:16", "9:16"]


async def test_fl2v_and_i2v_end_image_validation_and_runner(tmp_path: Path, monkeypatch):
    start_pic = tmp_path / "start.jpg"
    start_pic.write_bytes(b"start")
    end_pic = tmp_path / "end.jpg"
    end_pic.write_bytes(b"end")

    # Validation: fl2v requires both start and end frames; i2v rejects end_image without static_image; t2v rejects end_image
    with pytest.raises(ValidationError, match="requires both static_image"):
        JobRequest(mode=Mode.FL2V, static_image="inputs/a.jpg", rows=[JobRow(name="1", prompt="orbit")])
    with pytest.raises(ValidationError, match="end_image requires static_image"):
        JobRequest(mode=Mode.I2V, end_image="inputs/b.jpg", rows=[JobRow(name="1", prompt="orbit", image_prompt="x")])
    with pytest.raises(ValidationError, match="does not take an end image"):
        JobRequest(mode=Mode.T2V, end_image="inputs/b.jpg", rows=[JobRow(name="1", prompt="orbit")])

    # Runner: fl2v 6s routes both frames + interpolation 6s model key
    s_fl = FakeSession("a", tmp_path / "tmp_fl")
    runner = _runner_with(tmp_path, monkeypatch, [s_fl])
    spec_fl = JobSpec(
        mode=Mode.FL2V,
        duration=6,
        aspect_ratio="16:9",
        static_image=start_pic,
        end_image=end_pic,
        rows=[JobRow(name="1", prompt="orbit camera 180 degrees")],
        output_dir=tmp_path / "out_fl",
    )
    st, _, _ = await runner.run(spec_fl)
    assert st is JobState.DONE
    assert s_fl.model_keys == ["veo_3_1_interpolation_lite_6s_low_priority"]
    assert s_fl.sources == [start_pic]
    assert s_fl.end_sources == [end_pic]

    # Runner: i2v with static_image + end_image ALSO upgrades to interpolation model without making images
    s_i2v_fl = FakeSession("b", tmp_path / "tmp_i2v_fl")
    runner2 = _runner_with(tmp_path, monkeypatch, [s_i2v_fl])
    spec_i2v_fl = JobSpec(
        mode=Mode.I2V,
        duration=4,
        static_image=start_pic,
        end_image=end_pic,
        rows=[JobRow(name="1", prompt="push in and orbit")],
        output_dir=tmp_path / "out_i2v_fl",
    )
    st2, _, _ = await runner2.run(spec_i2v_fl)
    assert st2 is JobState.DONE
    assert s_i2v_fl.images_made == []
    assert s_i2v_fl.model_keys == ["veo_3_1_interpolation_lite_4s_low_priority"]
    assert s_i2v_fl.sources == [start_pic]
    assert s_i2v_fl.end_sources == [end_pic]


async def test_fast_lane_priority_and_preempts_large_batch(tmp_path: Path, monkeypatch):
    import asyncio

    class SlowSession(FakeSession):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.started_first = asyncio.Event()

        async def make_image(self, index, prompt, output_path, reference=None, **kwargs):
            self.started_first.set()
            await asyncio.sleep(0.03)
            return await super().make_image(index, prompt, output_path, reference=reference, **kwargs)

    session = SlowSession("a", tmp_path / "tmp")
    queue, repo, _ = await _queue(tmp_path, _runner_with(tmp_path, monkeypatch, [session]))
    await queue.start()

    # Submit a 25-row batch job (batch lane: > 20 rows) and wait until it starts working
    batch_rows = [JobRow(name=f"b{i}", image_prompt=f"bp{i}") for i in range(25)]
    batch = await queue.submit(JobRequest(mode=Mode.IMG, rows=batch_rows, title="big batch"))
    await asyncio.wait_for(session.started_first.wait(), timeout=2.0)

    # Queue another 22-row batch AND then two 2-row fast jobs
    batch2 = await queue.submit(JobRequest(mode=Mode.IMG, rows=[JobRow(name=f"c{i}", image_prompt=f"cp{i}") for i in range(22)], title="batch 2"))
    fast1 = await queue.submit(JobRequest(mode=Mode.IMG, rows=[JobRow(name=f"f{i}", image_prompt=f"fp{i}") for i in range(2)], title="fast 1"))
    fast2 = await queue.submit(JobRequest(mode=Mode.IMG, rows=[JobRow(name="g0", image_prompt="gp0")], title="fast 2"))

    # Fast jobs jump ahead of batch2 in queue position AND preempt the running big batch
    assert await queue.position(fast1.id) < await queue.position(batch2.id)
    assert await queue.position(fast2.id) < await queue.position(batch2.id)

    s_fast1 = await _until_finished(queue, fast1.id)
    s_fast2 = await _until_finished(queue, fast2.id)
    assert s_fast1.state is JobState.DONE and s_fast2.state is JobState.DONE

    # Cancel batch2 so test finishes fast, and verify the preempted first batch auto-resumes & finishes all 25 rows
    await queue.cancel(batch2.id)
    s_batch = await _until_finished(queue, batch.id)
    await queue.stop()

    assert s_batch.state is JobState.DONE
    assert s_batch.progress.images_done == 25 and s_batch.progress.remaining == 0
    assert s_fast1.finished_at <= s_batch.finished_at
    assert s_fast2.finished_at <= s_batch.finished_at
    await repo.close()


async def test_queue_at_keeps_one_reels_chunks_together(tmp_path: Path, monkeypatch):
    """fl-reel sends the reel's creation as queue_at: an earlier reel's fallback chunk goes before a newer reel's
    chunks queued earlier; jobs without it keep their creation order; the fast lane stays first."""
    import json
    from datetime import UTC, datetime, timedelta

    queue, repo, store = await _queue(tmp_path, _runner_with(tmp_path, monkeypatch, [FakeSession("a", tmp_path / "tmp")]))
    rows = lambda p, n=2: [JobRow(name=f"{p}{i}", image_prompt=f"{p}{i}") for i in range(n)]  # noqa: E731
    reel_a = datetime.now(UTC) - timedelta(hours=2)
    reel_b = reel_a + timedelta(minutes=5)
    b1 = await queue.submit(JobRequest(mode=Mode.IMG, rows=rows("b"), title="B — ИИ-кадры", queue_at=reel_b))
    plain = await queue.submit(JobRequest(mode=Mode.IMG, rows=rows("s"), title="сайт"))
    a_fallback = await queue.submit(JobRequest(mode=Mode.IMG, rows=rows("a"), title="A — запасные", queue_at=reel_a))
    big = await queue.submit(JobRequest(mode=Mode.IMG, rows=rows("x", 25), title="пакет", queue_at=reel_a - timedelta(days=1)))
    review = await queue.submit(JobRequest(mode=Mode.IMG, rows=rows("r", 1), title="B — замены",
                                           queue_at=reel_b - timedelta(days=7)))
    order = await repo.queued_ids()
    assert order == [review.id, a_fallback.id, b1.id, plain.id, big.id]
    assert (await repo.get(a_fallback.id)).queue_at == reel_a.replace(tzinfo=None)
    meta = json.loads((await store.get_bytes(f"jobs/{a_fallback.id}/meta.json")).decode("utf-8"))
    assert meta["queue_at"].startswith(reel_a.replace(tzinfo=None).isoformat()[:19])
    await repo.close()


def test_flash_modes_use_omni_1_2_and_old_keys_are_mapped():
    settings = Settings(_env_file=None)
    assert MODES[Mode.FLASH_I2V].video_model(settings, 10) == "macaron_cookie_r2v_10s"
    assert MODES[Mode.FLASH_T2V].video_model(settings, 4) == "macaron_cookie_t2v_4s"
    assert MODES[Mode.F2V].frame_video_model(settings, 10) == "macaron_cookie_i2v_10s"
    # a key stored in an old job (or sent by a client) is swapped for the successor
    assert current_video_model("abra_r2v_10s") == "macaron_cookie_r2v_10s"
    assert current_video_model("veo_3_1_r2v_lite_low_priority") == "veo_3_1_r2v_lite_low_priority"
    assert current_video_model(None) is None


async def test_retired_video_model_fails_the_job_without_skipping_rows(tmp_path: Path, monkeypatch):
    session = FakeSession("a", tmp_path / "tmp", retired_model=True)
    runner = _runner_with(tmp_path, monkeypatch, [session])
    spec = JobSpec(mode=Mode.FLASH_T2V, rows=[JobRow(name=str(i), prompt=f"p{i}") for i in range(3)],
                   output_dir=tmp_path / "out")

    state, progress, message = await runner.run(spec)

    assert state is JobState.FAILED and progress.skipped == 0
    assert "DEPRECATED_MODEL_KEY" in (message or "")
    assert not list((tmp_path / "out").glob("*.skip"))
