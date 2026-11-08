"""Shared job archive links: signed, time-limited, only that archive; work without a session and through forward_auth."""
import io
import time
import zipfile
from pathlib import Path

from src.core.settings import Settings
from src.storage.objects import LocalObjectStore
from tests.fakes import FakeSession
from tests.test_jobs import _runner_with


def test_shared_zip_link(tmp_path: Path, monkeypatch):
    from fastapi.testclient import TestClient

    from src.api.app import create_app
    from src.api import share

    settings = Settings(_env_file=None, database_url=f"sqlite+aiosqlite:///{tmp_path / 'db' / 'jobs.db'}",
                        work_dir=tmp_path / "work", api_token="secret", storage_dir=tmp_path / "bucket")
    store = LocalObjectStore(settings)
    runner = _runner_with(tmp_path, monkeypatch, [FakeSession("a", tmp_path / "tmp")])
    auth = {"Authorization": "Bearer secret"}
    with TestClient(create_app(settings, objects=store, runner=runner)) as client:
        job = client.post("/api/jobs", headers=auth, json={"mode": "i2v", "title": "Рим", "rows": [
            {"name": "1", "prompt": "p", "image_prompt": "i"}]}).json()
        for _ in range(200):
            if client.get(f"/api/jobs/{job['id']}", headers=auth).json()["state"] == "done":
                break
            time.sleep(0.02)
        assert client.post(f"/api/jobs/{job['id']}/zip/link").status_code == 401  # only signed in
        link = client.post(f"/api/jobs/{job['id']}/zip/link?kind=video", headers=auth).json()
        assert link["days"] == share.SHARE_DAYS and "/zip/shared?" in link["url"]

        got = client.get(link["url"])  # no session, no token
        assert got.status_code == 200 and got.headers["content-type"] == "application/zip"
        with zipfile.ZipFile(io.BytesIO(got.content)) as zf:
            assert zf.namelist() == ["1.mp4"]

        assert client.get(link["url"].replace("kind=video", "kind=image")).status_code == 403  # another archive
        assert client.get(link["url"][:-2] + "00").status_code == 403  # tampered signature
        other = client.post("/api/jobs", headers=auth, json={"mode": "i2v", "rows": [
            {"name": "1", "prompt": "p", "image_prompt": "i"}]}).json()
        assert client.get(link["url"].replace(job["id"], other["id"])).status_code == 403  # another job

        # Caddy forward_auth lets the shared link through, a bare archive url — not
        ok = client.get("/api/auth/verify", headers={"x-forwarded-uri": link["url"], "x-forwarded-method": "GET"})
        assert ok.status_code == 200
        bare = client.get("/api/auth/verify", headers={"x-forwarded-uri": f"/api/jobs/{job['id']}/zip"})
        assert bare.status_code == 401

        monkeypatch.setattr(share.time, "time", lambda: time.time_ns() / 1e9 + (share.SHARE_DAYS + 1) * 86400)
        assert client.get(link["url"]).status_code == 403  # expired
