import json
import time
from io import BytesIO
from pathlib import Path

from docx import Document
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.core.settings import Settings
from src.infographics import service as service_module


def _docx() -> bytes:
    doc = Document()
    doc.add_paragraph("In 1066 William the Conqueror landed at Pevensey.")
    buffer = BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


async def fake_stage(self, run_id, stage, args, cwd, log_path, entries=None, videos_dir=None):
    """search: two subjects, one with an image; render: a clip per plan item."""
    if stage == "search":
        out = Path(args[args.index("--output-dir") + 1])
        out.mkdir(parents=True, exist_ok=True)
        (out / "1.1.jpg").write_bytes(b"jpg")
        subjects = [
            {"paragraph_number": 1, "paragraph": "p", "personality": {"name": "William", "years": "1028 — 1087"}, "category": "people", "images": [{"file": "1.1.jpg", "source_id": "x", "url": "u"}]},
            {"paragraph_number": 1, "paragraph": "p", "personality": {"name": "Nobody"}, "category": "people", "images": []},
        ]
        (out / "scenario.json").write_text(json.dumps(subjects))
    else:
        plan = json.loads(Path(args[-1]).read_text())
        for item in plan["items"]:
            Path(item["output"]).write_bytes(b"mp4")
        await self._upload_videos(run_id, entries, videos_dir)


def test_infographics_api_flow(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(service_module.InfographicsService, "_stage", fake_stage)
    settings = Settings(
        _env_file=None,
        auth_required=False,
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'db.sqlite'}",
        work_dir=tmp_path / "work",
        storage_dir=tmp_path / "storage",
        accounts_dir=tmp_path / "accounts",
    )
    with TestClient(create_app(settings)) as client:
        assert {c["id"] for c in client.get("/api/infographics/categories").json()} == {"people", "places", "artifacts"}
        assert client.post("/api/infographics/runs", files={"file": ("s.txt", b"x")}).status_code == 422
        assert client.post("/api/infographics/runs", data={"categories": "dragons"}, files={"file": ("s.docx", _docx())}).status_code == 422

        run = client.post("/api/infographics/runs", data={"categories": "people,places"}, files={"file": ("hastings.docx", _docx())}).json()
        for _ in range(100):
            detail = client.get(f"/api/infographics/runs/{run['id']}").json()
            if detail["state"] in ("done", "failed"):
                break
            time.sleep(0.02)

        assert detail["state"] == "done" and detail["done"] == 1 and detail["total"] == 1
        [card] = detail["cards"]
        assert card["name"] == "William" and card["video_url"].endswith(f"/infographics/{run['id']}/videos/1.1.mp4")
        assert client.get(card["video_url"].removeprefix("http://127.0.0.1:8000")).content == b"mp4"
        assert not (tmp_path / "work" / "infographics" / run["id"]).exists()

        assert client.delete(f"/api/infographics/runs/{run['id']}").status_code == 204
        assert not (tmp_path / "storage" / "infographics" / run["id"]).exists()


async def test_infographics_sigterm_is_requeued_not_failed(tmp_path: Path, monkeypatch):
    import sys
    from src.core.db import Database
    from src.storage.objects import LocalObjectStore

    settings = Settings(
        _env_file=None,
        auth_required=False,
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'db.sqlite'}",
        work_dir=tmp_path / "work",
        storage_dir=tmp_path / "storage",
        accounts_dir=tmp_path / "accounts",
    )
    db = Database(settings.database_url)
    await db.init()
    store = LocalObjectStore(settings)
    await store.ensure_bucket()
    svc = service_module.InfographicsService(db, store, settings)

    # Simulate a subprocess killed by SIGTERM (exit code -15 on POSIX)
    if sys.platform != "win32":
        import asyncio
        import signal

        log_path = tmp_path / "stage.log"
        raised_cancelled = False
        try:
            await svc._stage(
                "dummy",
                "search",
                [sys.executable, "-c", f"import os, signal; os.kill(os.getpid(), {int(signal.SIGTERM)})"],
                tmp_path,
                log_path,
            )
        except asyncio.CancelledError:
            raised_cancelled = True
        assert raised_cancelled

    # Also verify start() requeues any run previously marked failed with code -15
    rec = await svc.create("presidents.docx", _docx(), ["people"], False)
    await svc._set(rec.id, state="failed", error="search stage exited with code -15 — see log.txt")
    monkeypatch.setattr(service_module.InfographicsService, "_stage", fake_stage)
    await svc.start()
    for _ in range(100):
        cur = await svc.run(rec.id)
        if cur.state == "done":
            break
        await asyncio.sleep(0.02)
    await svc.stop()
    assert (await svc.run(rec.id)).state == "done"
    await db.close()


async def fake_subjects_stage(self, run_id, stage, args, cwd, log_path, entries=None, videos_dir=None):
    """search with given subjects: no docx, one card per subject named by its key."""
    if stage == "search":
        assert "--subjects" in args and "--categories" not in args
        given = json.loads(Path(args[args.index("--subjects") + 1]).read_text())
        out = Path(args[args.index("--output-dir") + 1])
        out.mkdir(parents=True, exist_ok=True)
        subjects = []
        for i, s in enumerate(given, 1):
            (out / f"{s['paragraph_number']}.{i}.jpg").write_bytes(b"jpg")
            subjects.append({"paragraph_number": s["paragraph_number"], "paragraph": s["paragraph"], "key": s["key"],
                             "personality": {"name": s["name"]}, "category": s["category"],
                             "images": [{"file": f"{s['paragraph_number']}.{i}.jpg", "source_id": str(i), "url": "u"}]})
        (out / "scenario.json").write_text(json.dumps(subjects))
    else:
        await fake_stage(self, run_id, stage, args, cwd, log_path, entries, videos_dir)


def test_given_subjects_from_the_reels_brain(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(service_module.InfographicsService, "_stage", fake_subjects_stage)
    settings = Settings(
        _env_file=None,
        auth_required=False,
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'db.sqlite'}",
        work_dir=tmp_path / "work",
        storage_dir=tmp_path / "storage",
        accounts_dir=tmp_path / "accounts",
    )
    subjects = [{"key": "3.2", "paragraph_number": 3, "paragraph": "Harold fell.", "name": "Harold Godwinson",
                 "query": "Harold Godwinson, King of England", "category": "people"},
                {"key": "5.1", "paragraph_number": 5, "paragraph": "The battle.", "name": "Battle of Hastings",
                 "category": "places"}]
    with TestClient(create_app(settings)) as client:
        bad = client.post("/api/infographics/runs", data={"subjects": json.dumps([{"key": "a", "name": "x", "category": "dragons"}])})
        assert bad.status_code == 422
        assert client.post("/api/infographics/runs", data={"subjects": "[]"}).status_code == 422
        run = client.post("/api/infographics/runs", data={"subjects": json.dumps(subjects), "title": "Ролик"}).json()
        assert run["scenario_name"] == "Ролик" and run["categories"] == ["people", "places"]
        for _ in range(100):
            detail = client.get(f"/api/infographics/runs/{run['id']}").json()
            if detail["state"] in ("done", "failed"):
                break
            time.sleep(0.02)
        assert detail["state"] == "done", detail
        assert [c["id"] for c in detail["cards"]] == ["3.2", "5.1"]
        assert detail["cards"][0]["video_url"].endswith(f"/infographics/{run['id']}/videos/3.2.mp4")


def test_exact_wikipedia_titles_search_commons_by_the_name():
    """Мозг «Роликов» шлёт точное название статьи (28.11): Wikidata берёт его целиком, свободный поиск Commons и
    проверка релевантности — имя без уточнения в скобках."""
    from src.infographics.services.wikimedia import _search_subject

    assert _search_subject("Grafton (ship)") == "Grafton"
    assert _search_subject("Thomas Musgrave (sailor), captain of the Grafton") == "Thomas Musgrave"
    assert _search_subject("Battle of Hastings, 1066 Norman conquest") == "Battle of Hastings"
    assert _search_subject("(film)") == "(film)"  # одно уточнение — оставить как есть


async def test_two_runs_at_once_search_one_at_a_time(tmp_path: Path, monkeypatch):
    """«Графика» for a batch of reels: two runs go side by side — one renders while the next one searches; the search
    stays one at a time (Wikimedia throttles per process), the renders split Remotion's tabs."""
    import asyncio

    from src.core.db import Database
    from src.storage.objects import LocalObjectStore

    settings = Settings(
        _env_file=None,
        auth_required=False,
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'db.sqlite'}",
        work_dir=tmp_path / "work",
        storage_dir=tmp_path / "storage",
        accounts_dir=tmp_path / "accounts",
    )
    assert settings.infographics_parallel_runs == 2
    db = Database(settings.database_url)
    await db.init()
    store = LocalObjectStore(settings)
    await store.ensure_bucket()
    svc = service_module.InfographicsService(db, store, settings)
    monkeypatch.setattr(service_module.os, "cpu_count", lambda: 16)

    now = {"search": 0, "render": 0, "runs": set()}
    peak = {"search": 0, "render": 0, "runs": 0}
    tabs: list[int | None] = []

    async def slow_stage(self, run_id, stage, args, cwd, log_path, entries=None, videos_dir=None):
        now[stage] += 1
        now["runs"].add(run_id)
        peak[stage] = max(peak[stage], now[stage])
        peak["runs"] = max(peak["runs"], len(now["runs"]))
        if stage == "render":
            tabs.append(json.loads(Path(args[-1]).read_text())["concurrency"])
        await asyncio.sleep(0.4 if stage == "render" else 0.1)  # the render is the long part, as on the server
        await fake_stage(self, run_id, stage, args, cwd, log_path, entries, videos_dir)
        now[stage] -= 1
        if stage == "render":
            now["runs"].discard(run_id)

    monkeypatch.setattr(service_module.InfographicsService, "_stage", slow_stage)
    runs = [await svc.create(f"reel{i}.docx", _docx(), ["people"], False) for i in range(3)]
    await svc.start()
    for _ in range(300):
        states = [(await svc.run(r.id)).state for r in runs]
        if all(s == "done" for s in states):
            break
        await asyncio.sleep(0.02)
    await svc.stop()
    await db.close()
    assert states == ["done"] * 3
    assert peak == {"search": 1, "render": 2, "runs": 2}  # never two searches, never a third run
    assert tabs[0] == 8 and 4 in tabs  # alone — half the threads; beside another render — half of that


async def test_a_first_video_run_does_not_wait_for_a_batch_of_reels(tmp_path: Path, monkeypatch):
    """fl-reel's order for a new user's first video (priority) comes while two reels' runs take both places: it starts
    at once beyond them, searches beside a running search and is done long before them; the third reel's run waits."""
    import asyncio

    from src.core.db import Database
    from src.storage.objects import LocalObjectStore

    settings = Settings(
        _env_file=None,
        auth_required=False,
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'db.sqlite'}",
        work_dir=tmp_path / "work",
        storage_dir=tmp_path / "storage",
        accounts_dir=tmp_path / "accounts",
    )
    db = Database(settings.database_url)
    await db.init()
    store = LocalObjectStore(settings)
    await store.ensure_bucket()
    svc = service_module.InfographicsService(db, store, settings)
    searching: set[str] = set()
    beside: dict[str, bool] = {}
    quick: set[str] = set()

    async def stage(self, run_id, stage, args, cwd, log_path, entries=None, videos_dir=None):
        if stage == "search":
            beside[run_id] = bool(searching)
            searching.add(run_id)
            await asyncio.sleep(0.05 if run_id in quick else 1.0)
            searching.discard(run_id)
        else:
            await asyncio.sleep(0.05 if run_id in quick else 2.0)
        await fake_stage(self, run_id, stage, args, cwd, log_path, entries, videos_dir)

    monkeypatch.setattr(service_module.InfographicsService, "_stage", stage)
    team = [await svc.create(f"reel{i}.docx", _docx(), ["people"], False) for i in range(3)]
    await svc.start()
    for _ in range(100):  # both places taken: one searching, one waiting for the search
        if len(svc._running) == 2:
            break
        await asyncio.sleep(0.01)
    assert len(svc._running) == 2
    first = await svc.create("first", _docx(), ["people"], False, priority=True)
    quick.add(first.id)
    for _ in range(200):
        if (await svc.run(first.id)).state == "done":
            break
        await asyncio.sleep(0.02)
    first_state = (await svc.run(first.id)).state
    team_states = [(await svc.run(r.id)).state for r in team]
    await svc.stop()
    await db.close()
    assert first_state == "done" and "done" not in team_states  # done before any reel's run
    assert team_states[2] == "queued"  # the third reel still waits for a place
    assert beside[first.id]  # searched while a reel's run was searching
