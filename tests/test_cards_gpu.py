"""Card renders on the GPU worker (render-pc): the queue and a run that goes through it (15.12)."""

import json
import threading
import time
from io import BytesIO
from pathlib import Path

import pytest
from docx import Document
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.core.settings import Settings
from src.infographics import gpu as gpu_module
from src.infographics import service as service_module
from src.infographics.gpu import CardsGpu, GpuJobGone


def _docx() -> bytes:
    doc = Document()
    doc.add_paragraph("In 1066 William the Conqueror landed at Pevensey.")
    buffer = BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        auth_required=False,
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'db.sqlite'}",
        work_dir=tmp_path / "work",
        storage_dir=tmp_path / "storage",
        accounts_dir=tmp_path / "accounts",
    )


def _wait(client: TestClient, run_id: str, seconds: float = 10.0) -> dict:
    deadline = time.time() + seconds
    while time.time() < deadline:
        detail = client.get(f"/api/infographics/runs/{run_id}").json()
        if detail["state"] in ("done", "failed"):
            return detail
        time.sleep(0.02)
    raise AssertionError(f"run {run_id} did not finish: {detail}")


def test_queue_claim_upload_and_lease(tmp_path: Path, monkeypatch):
    gpu = CardsGpu(min_free_gb=15)
    assert not gpu.available()
    gpu.heartbeat({"worker_id": "render-pc", "capabilities": ["montage"], "free_gb": 50})
    assert not gpu.available()  # a worker without `cards` (an old one) does not count
    gpu.heartbeat({"worker_id": "render-pc", "capabilities": ["montage", "cards"], "free_gb": 50})
    assert gpu.available()

    (tmp_path / "img").mkdir()
    (tmp_path / "img" / "1.1.jpg").write_bytes(b"jpg")
    job = gpu.enqueue("run1", tmp_path / "img", tmp_path / "videos", [{"image": "1.1.jpg", "props": {"name": "W"}, "output": "1.1.mp4"}])
    assert gpu.claim("render-pc", free_gb=5) is None  # little disk — no job
    assert gpu.claim("render-pc", free_gb=50) is job and job.status == "running"
    assert gpu.claim("render-pc", free_gb=50) is None

    assert gpu.image(job.id, "render-pc", "1.1.jpg").read_bytes() == b"jpg"
    for bad in ("../secret.jpg", "2.2.jpg"):
        with pytest.raises((GpuJobGone, ValueError)):
            gpu.image(job.id, "render-pc", bad)
    with pytest.raises(GpuJobGone):
        gpu.upload_path(job.id, "render-pc", "other.mp4")
    with pytest.raises(GpuJobGone):
        gpu.progress(job.id, "someone-else")
    assert gpu.upload_path(job.id, "render-pc", "1.1.mp4") == (tmp_path / "videos" / "1.1.mp4").resolve()

    monkeypatch.setattr(gpu_module, "LEASE_SEC", -1.0)
    gpu.progress(job.id, "render-pc")  # the lease is renewed — and right away out of date in this test
    gpu.expire()
    assert job.status == "failed" and "lease" in job.error
    with pytest.raises(GpuJobGone):
        gpu.finish(job.id, "render-pc")


def _fake_search(self, run_id, stage, args, cwd, log_path, entries=None, videos_dir=None):
    """search: two subjects with images; render on the server: a clip per plan item (counted)."""
    if stage == "search":
        out = Path(args[args.index("--output-dir") + 1])
        out.mkdir(parents=True, exist_ok=True)
        subjects = []
        for n, name in ((1, "William"), (2, "Harold")):
            (out / f"1.{n}.jpg").write_bytes(b"jpg")
            subjects.append({"paragraph_number": 1, "paragraph": "p", "personality": {"name": name, "years": ""},
                             "category": "people", "images": [{"file": f"1.{n}.jpg", "source_id": "x", "url": "u"}]})
        (out / "scenario.json").write_text(json.dumps(subjects))
        return
    plan = json.loads(Path(args[-1]).read_text())
    self.server_rendered = getattr(self, "server_rendered", []) + [Path(i["output"]).name for i in plan["items"]]
    for item in plan["items"]:
        Path(item["output"]).write_bytes(b"cpu-mp4")


def _worker(client: TestClient, stop: threading.Event, fail_after: int | None = None) -> None:
    """render-pc in a thread: heartbeat, claim, download the images, upload clips, complete (or fail)."""
    while not stop.is_set():
        client.post("/api/gpu/cards/heartbeat", json={"worker_id": "render-pc", "capabilities": ["cards"], "free_gb": 80})
        job = client.post("/api/gpu/cards/claim", json={"worker_id": "render-pc", "free_gb": 80}).json()["job"]
        if not job:
            time.sleep(0.01)
            continue
        for n, item in enumerate(job["items"]):
            if fail_after is not None and n >= fail_after:
                client.post(f"/api/gpu/cards/jobs/{job['id']}/fail", json={"worker_id": "render-pc", "error": "chrome crashed"})
                break
            assert client.get(f"/api/gpu/cards/jobs/{job['id']}/files/{item['image']}").content == b"jpg"
            r = client.post(f"/api/gpu/cards/jobs/{job['id']}/upload/{item['output']}", content=b"gpu-mp4")
            assert r.status_code == 200, r.text
            client.post(f"/api/gpu/cards/jobs/{job['id']}/progress", json={"worker_id": "render-pc", "done": n + 1})
        else:
            client.post(f"/api/gpu/cards/jobs/{job['id']}/complete", json={"worker_id": "render-pc"})


@pytest.mark.parametrize("fail_after", [None, 1])
def test_a_run_renders_on_the_gpu_worker(tmp_path: Path, monkeypatch, fail_after):
    monkeypatch.setattr(service_module, "POLL_SECONDS", 0.02)

    async def stage(self, *a, **kw):
        return _fake_search(self, *a, **kw)

    monkeypatch.setattr(service_module.InfographicsService, "_stage", stage)
    app = create_app(_settings(tmp_path))
    with TestClient(app) as client:
        stop = threading.Event()
        worker = threading.Thread(target=_worker, args=(client, stop, fail_after), daemon=True)
        worker.start()
        try:
            for _ in range(100):  # the worker is online before the run renders
                if client.get("/api/gpu/cards/status").json()["available"]:
                    break
                time.sleep(0.01)
            run = client.post("/api/infographics/runs", data={"categories": "people"}, files={"file": ("h.docx", _docx())}).json()
            detail = _wait(client, run["id"])
        finally:
            stop.set()
            worker.join(timeout=5)
        assert detail["state"] == "done" and detail["done"] == 2
        service = app.state.infographics
        videos = {c["id"]: client.get(c["video_url"].removeprefix("http://127.0.0.1:8000")).content for c in detail["cards"]}
        if fail_after is None:
            assert videos == {"1.1": b"gpu-mp4", "1.2": b"gpu-mp4"}
            assert not getattr(service, "server_rendered", [])
        else:  # the worker gave up after one card — the server renders the other one
            assert videos == {"1.1": b"gpu-mp4", "1.2": b"cpu-mp4"}
            assert service.server_rendered == ["1.2.mp4"]
        [job] = client.get("/api/gpu/cards/status").json()["jobs"]
        assert job["status"] == ("done" if fail_after is None else "failed")


def test_no_worker_renders_on_the_server(tmp_path: Path, monkeypatch):
    async def stage(self, *a, **kw):
        return _fake_search(self, *a, **kw)

    monkeypatch.setattr(service_module.InfographicsService, "_stage", stage)
    app = create_app(_settings(tmp_path))
    with TestClient(app) as client:
        run = client.post("/api/infographics/runs", data={"categories": "people"}, files={"file": ("h.docx", _docx())}).json()
        detail = _wait(client, run["id"])
        assert detail["state"] == "done" and sorted(app.state.infographics.server_rendered) == ["1.1.mp4", "1.2.mp4"]
        assert client.get("/api/gpu/cards/status").json()["jobs"] == []
