import hashlib
import hmac
import json
import re
import time
from pathlib import Path

from fastapi.testclient import TestClient

from src.api.app import create_app
from src.auth.mailer import EmailMessage, ResendMailer
from src.core.settings import Settings
from src.remake.client import LokiApiError, LokiClient


def _settings(tmp_path: Path, **extra) -> Settings:
    return Settings(
        _env_file=None,
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'db.sqlite'}",
        work_dir=tmp_path / "work",
        storage_dir=tmp_path / "storage",
        accounts_dir=tmp_path / "accounts",
        frontend_url="https://motionpr.org",
        loki_api_url="https://loki.test",
        loki_api_token="loki_test_secret_token",
        loki_webhook_secret="whsec_test_secret",
        **extra,
    )


def _mailer() -> tuple[ResendMailer, list[EmailMessage]]:
    outbox: list[EmailMessage] = []

    async def capture(msg: EmailMessage) -> None:
        outbox.append(msg)

    return ResendMailer(sender=capture), outbox


def _register_and_verify(client: TestClient, outbox: list[EmailMessage], username: str, email: str) -> dict:
    reg = client.post(
        "/api/auth/register",
        json={"username": username, "email": email, "password": "password123"},
    )
    assert reg.status_code == 202
    code = re.search(r"\b(\d{6})\b", outbox[-1].text).group(1)  # type: ignore[union-attr]
    ver = client.post("/api/auth/email/verify/confirm", json={"email": email, "code": code})
    assert ver.status_code == 200
    return ver.json()


class FakeLokiClient(LokiClient):
    def __init__(self) -> None:
        super().__init__("https://loki.test", "loki_test_secret_token", "whsec_test_secret")
        self.analyze_calls = 0
        self.create_calls = 0
        self.expire_first_create = False

    async def health(self) -> dict:
        return {"status": "ok", "service": "loki-remake-test"}

    async def analyze_upload(self, video_bytes: bytes, filename: str, max_people: int = 8) -> dict:
        self.analyze_calls += 1
        return {
            "analysis_id": f"loki_a_{self.analyze_calls}",
            "width": 1280,
            "height": 720,
            "fps": 24.0,
            "duration_sec": 12.5,
            "has_audio": True,
            "people": [
                {
                    "person_id": "person_1",
                    "label": "Мужчина в пиджаке",
                    "description_en": "Man in suit",
                    "avatar_url": "/v1/analyses/loki_a_1/people/person_1.jpg",
                    "appearances": 14,
                    "screen_time_ratio": 0.72,
                    "bbox": [0.2, 0.1, 0.3, 0.6],
                }
            ],
        }

    async def download_avatar(self, avatar_url: str) -> bytes:
        return b"\xff\xd8\xff\xe0fake-jpeg-avatar"

    async def create_job_upload(self, **kwargs) -> dict:
        self.create_calls += 1
        if self.expire_first_create and self.create_calls == 1:
            raise LokiApiError(404, "analysis expired")
        return {
            "job_id": f"loki_j_{self.create_calls}",
            "external_job_id": kwargs.get("external_job_id"),
            "preset": "fusion_4st",
            "stage": "queued",
            "deduplicated": False,
        }

    async def get_job(self, loki_job_id: str) -> dict:
        return {
            "job_id": loki_job_id,
            "stage": "rendering",
            "step": 2,
            "total_steps": 4,
            "message": "Rendering...",
            "gpu_name": "H100",
        }

    async def download_result(self, loki_job_id: str) -> bytes:
        return b"\x00\x00\x00\x18ftypmp42fake-result-mp4-bytes"


def test_remake_admin_only_full_flow_webhook_hmac_and_analytics(tmp_path: Path):
    mailer, outbox = _mailer()
    app = create_app(_settings(tmp_path), mailer=mailer)

    with TestClient(app) as admin_c, TestClient(app) as user_c, TestClient(app) as anon_c:
        fake_loki = FakeLokiClient()
        app.state.remake.client = fake_loki

        _register_and_verify(admin_c, outbox, "adminboss", "boss@example.com")
        _register_and_verify(user_c, outbox, "regularuser", "user@example.com")

        # Non-admin gets 403 on all /api/remake/* endpoints
        assert user_c.get("/api/remake/templates").status_code == 403
        assert user_c.get("/api/remake/jobs").status_code == 403
        assert user_c.get("/api/remake/analytics").status_code == 403

        # 1. Admin uploads a video for analysis
        ana_res = admin_c.post(
            "/api/remake/analyses/upload",
            files={"video": ("scene.mp4", b"\x00\x00\x00\x18ftypmp42video", "video/mp4")},
            data={"title": "Офис мем", "max_people": "6"},
        )
        assert ana_res.status_code == 201, ana_res.text
        ana = ana_res.json()
        assert ana["duration_sec"] == 12.5
        assert len(ana["people"]) == 1
        assert ana["people"][0]["avatar_url"] is not None

        # 2. Save as reusable template
        tpl_res = admin_c.post(
            "/api/remake/templates",
            json={"analysis_id": ana["id"], "title": "Сцена из Офиса", "category": "Мемы", "is_public": True},
        )
        assert tpl_res.status_code == 201, tpl_res.text
        tpl = tpl_res.json()
        assert tpl["uses_count"] == 0

        # 3. Upload ref portrait image
        ref_res = admin_c.post(
            "/api/remake/ref-image",
            files={"file": ("jensen.jpg", b"\xff\xd8\xff\xe0portrait", "image/jpeg")},
        )
        assert ref_res.status_code == 201, ref_res.text
        ref_key = ref_res.json()["key"]

        # 4. Launch job (and simulate expired analysis_id on first call -> transparent re-analysis!)
        fake_loki.expire_first_create = True
        job_res = admin_c.post(
            "/api/remake/jobs",
            json={
                "analysis_id": ana["id"],
                "template_id": tpl["id"],
                "title": "Дженсен в Офисе",
                "targets": [{"person_id": "person_1", "ref_image_key": ref_key}],
                "preset": "auto",
                "short_edge": 736,
                "use_cache": True,
            },
        )
        assert job_res.status_code == 202, job_res.text
        job = job_res.json()
        assert fake_loki.analyze_calls == 2  # initial + transparent re-analysis
        assert job["preset_resolved"] == "fusion_4st"
        assert job["submit_sec"] is not None

        # 5. Webhook rejects invalid HMAC signature with 401
        wh_payload = json.dumps(
            {
                "job_id": job["loki_job_id"],
                "external_job_id": job["id"],
                "stage": "done",
                "elapsed_sec": 195.4,
                "est_cost_usd": 0.42,
                "gpu_name": "H100",
                "cache_hit": False,
                "output_mb": 4.8,
            }
        ).encode("utf-8")
        bad_wh = anon_c.post(
            "/api/webhooks/loki",
            content=wh_payload,
            headers={"X-Loki-Signature": "sha256=deadbeef", "Content-Type": "application/json"},
        )
        assert bad_wh.status_code == 401

        # 6. Valid HMAC signature triggers R2 archival and computes total_e2e_sec
        good_sig = "sha256=" + hmac.new(b"whsec_test_secret", wh_payload, hashlib.sha256).hexdigest()
        ok_wh = anon_c.post(
            "/api/webhooks/loki",
            content=wh_payload,
            headers={"X-Loki-Signature": good_sig, "Content-Type": "application/json"},
        )
        assert ok_wh.status_code == 200, ok_wh.text

        # Wait briefly for background _finalize_download to finish
        final_job = None
        for _ in range(30):
            final_job = admin_c.get(f"/api/remake/jobs/{job['id']}").json()
            if final_job["stage"] == "done":
                break
            time.sleep(0.05)

        assert final_job is not None
        assert final_job["stage"] == "done"
        assert final_job["result_url"] is not None
        assert final_job["est_cost_usd"] == 0.42
        assert final_job["loki_elapsed_sec"] == 195.4
        assert final_job["download_r2_sec"] is not None
        assert final_job["total_e2e_sec"] is not None

        # 7. Public sharing works without login and exposes author_ref_code (no private cost/email)
        assert anon_c.get(f"/api/remake/public/{final_job['share_slug']}").status_code == 404
        sh = admin_c.post(f"/api/remake/jobs/{job['id']}/share", json={"is_shared": True})
        assert sh.status_code == 200
        assert sh.json()["share_url"] == f"https://motionpr.org/r/{final_job['share_slug']}"

        pub = anon_c.get(f"/api/remake/public/{final_job['share_slug']}")
        assert pub.status_code == 200
        pub_data = pub.json()
        assert pub_data["title"] == "Дженсен в Офисе"
        assert pub_data["video_url"]
        assert pub_data["author_ref_code"] is not None
        assert "est_cost_usd" not in pub_data

        # 8. Analytics endpoint returns cost & timing totals
        stats_res = admin_c.get("/api/remake/analytics?days=30")
        assert stats_res.status_code == 200
        stats = stats_res.json()
        assert stats["totals"]["total_jobs"] == 1
        assert stats["totals"]["done_jobs"] == 1
        assert stats["totals"]["total_cost_usd"] == 0.42
        assert stats["totals"]["avg_e2e_sec"] is not None
        assert len(stats["by_preset"]) == 1

        # 9. Promote finished job as viral template preview, and test direct preview upload
        promote = admin_c.patch(f"/api/remake/templates/{tpl['id']}", json={"preview_job_id": job["id"]})
        assert promote.status_code == 200, promote.text
        assert promote.json()["has_preview"] is True
        assert promote.json()["preview_url"] is not None
        assert promote.json()["preview_job_id"] == job["id"]

        up_prev = admin_c.post(
            f"/api/remake/templates/{tpl['id']}/preview",
            files={"video": ("viral.mp4", b"\x00\x00\x00\x18ftypmp42viral", "video/mp4")},
        )
        assert up_prev.status_code == 200, up_prev.text
        assert up_prev.json()["has_preview"] is True
        assert up_prev.json()["preview_job_id"] is None
