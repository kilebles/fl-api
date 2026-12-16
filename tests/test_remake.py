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

    async def analyze_upload(self, video_bytes: bytes, filename: str, max_people: int = 3) -> dict:
        self.analyze_calls += 1
        custom = getattr(self, "custom_people", None)
        return {
            "analysis_id": f"loki_a_{self.analyze_calls}",
            "width": 1280,
            "height": 720,
            "fps": 24.0,
            "duration_sec": 12.5,
            "has_audio": True,
            "people": custom
            if custom is not None
            else [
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
        bad_max = admin_c.post(
            "/api/remake/analyses/upload",
            files={"video": ("scene.mp4", b"\x00\x00\x00\x18ftypmp42video", "video/mp4")},
            data={"title": "Офис мем", "max_people": "4"},
        )
        assert bad_max.status_code == 422

        ana_res = admin_c.post(
            "/api/remake/analyses/upload",
            files={"video": ("scene.mp4", b"\x00\x00\x00\x18ftypmp42video", "video/mp4")},
            data={"title": "Офис мем", "max_people": "3"},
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

        # 10. Top-3 prominent character limit & filtering of tiny background extras
        fake_loki.custom_people = [
            {
                "person_id": "person_bg",
                "label": "Прохожий на фоне",
                "description_en": "tiny background extra",
                "appearances": 18,
                "screen_time_ratio": 0.75,
                "bbox": [0.02, 0.1, 0.03, 0.04],
            },
            {
                "person_id": "person_1",
                "label": "Главный 1",
                "description_en": "lead 1",
                "appearances": 16,
                "screen_time_ratio": 0.67,
                "bbox": [0.1, 0.1, 0.30, 0.45],
            },
            {
                "person_id": "person_2",
                "label": "Главный 2",
                "description_en": "lead 2",
                "appearances": 14,
                "screen_time_ratio": 0.58,
                "bbox": [0.4, 0.1, 0.25, 0.40],
            },
            {
                "person_id": "person_3",
                "label": "Главный 3",
                "description_en": "lead 3",
                "appearances": 12,
                "screen_time_ratio": 0.50,
                "bbox": [0.7, 0.1, 0.22, 0.35],
            },
            {
                "person_id": "person_4",
                "label": "Четвёртый",
                "description_en": "fourth",
                "appearances": 10,
                "screen_time_ratio": 0.42,
                "bbox": [0.5, 0.2, 0.18, 0.28],
            },
        ]
        top3_ana = admin_c.post(
            "/api/remake/analyses/upload",
            files={"video": ("crowd.mp4", b"\x00\x00\x00\x18ftypmp42crowd", "video/mp4")},
            data={"title": "Массовка"},
        )
        assert top3_ana.status_code == 201, top3_ana.text
        top3_ids = [p["person_id"] for p in top3_ana.json()["people"]]
        assert top3_ids == ["person_1", "person_2", "person_3"]

        # Reject >3 targets on job creation
        too_many_targets = admin_c.post(
            "/api/remake/jobs",
            json={
                "analysis_id": top3_ana.json()["id"],
                "targets": [
                    {"person_id": f"person_{i}", "ref_image_key": ref_key}
                    for i in range(1, 5)
                ],
            },
        )
        assert too_many_targets.status_code == 422


def test_partner_b2b_api_keys_docs_isolation_qa_and_factual_cost(tmp_path: Path):
    mailer, outbox = _mailer()
    app = create_app(_settings(tmp_path), mailer=mailer)

    with TestClient(app) as admin_c, TestClient(app) as anon_c:
        fake_loki = FakeLokiClient()
        app.state.remake.client = fake_loki
        _register_and_verify(admin_c, outbox, "adminboss", "boss@example.com")

        # 1. Public Scalar Docs + OpenAPI spec (no auth, isolated to /api/v1/remake/*)
        docs_res = anon_c.get("/api/v1/remake/docs")
        assert docs_res.status_code == 200
        assert "minimax3" in docs_res.text
        assert "@scalar/api-reference" in docs_res.text
        assert "/api/v1/remake/openapi.json" in docs_res.text

        spec_res = anon_c.get("/api/v1/remake/openapi.json")
        assert spec_res.status_code == 200
        spec = spec_res.json()
        assert spec["info"]["title"] == "minimax3"
        paths = set(spec["paths"].keys())
        assert "/api/v1/remake/jobs/upload" in paths
        assert "/api/v1/remake/analyses/upload" in paths
        assert "/api/v1/remake/analyses/{analysis_id}/people/{person_id}.jpg" in paths
        assert all(p.startswith("/api/v1/remake") for p in paths)
        assert "est_cost_usd" in spec["components"]["schemas"]["JobResponse"]["properties"]
        assert "cost_breakdown" in spec["components"]["schemas"]["JobResponse"]["properties"]
        assert "error_code" in spec["components"]["schemas"]["JobResponse"]["properties"]
        err_schema = spec["components"]["schemas"]["ErrorResponseOut"]["properties"]["error_code"]
        assert err_schema["enum"] == ["person_not_found", "too_many_refs", "moderation", "internal_error"]
        upload_rb = spec["paths"]["/api/v1/remake/jobs/upload"]["post"]["requestBody"]["content"]["multipart/form-data"]["schema"]
        upload_name = upload_rb["$ref"].split("/")[-1]
        upload_props = spec["components"]["schemas"][upload_name]["properties"]
        short_edge_schema = upload_props["short_edge"]
        if "$ref" in short_edge_schema:
            se_ref = short_edge_schema["$ref"].split("/")[-1]
            short_edge_enum = spec["components"]["schemas"][se_ref].get("enum")
        else:
            short_edge_enum = short_edge_schema.get("enum") or next(
                (item.get("enum") for item in short_edge_schema.get("anyOf", []) if "enum" in item),
                None,
            )
        assert short_edge_enum == [480, 736]

        spec_no_servers = {k: v for k, v in spec.items() if k != "servers"}
        combined_text = (json.dumps(spec_no_servers) + "\n" + docs_res.text).lower()
        for forbidden in ("loki", "partner", "b2b", "company"):
            assert forbidden not in combined_text, f"Unexpected {forbidden!r} in public docs/spec"

        # 2. Admin creates two company keys (Acme & Beta)
        k1_res = admin_c.post(
            "/api/remake/api-keys",
            json={"company_name": "Acme Corp", "note": "pilot"},
        )
        assert k1_res.status_code == 201, k1_res.text
        k1 = k1_res.json()
        assert k1["api_key"].startswith("rk_")
        assert k1["webhook_secret"].startswith("rkwh_")

        k2_res = admin_c.post(
            "/api/remake/api-keys",
            json={"company_name": "Beta Studio"},
        )
        assert k2_res.status_code == 201
        k2 = k2_res.json()

        # Verify forward_auth /api/auth/verify handles rk_ and docs cleanly
        assert anon_c.get(
            "/api/auth/verify",
            headers={"X-Forwarded-Method": "GET", "X-Forwarded-Uri": "/api/v1/remake/docs"},
        ).status_code == 200
        assert anon_c.get(
            "/api/auth/verify",
            headers={
                "X-Forwarded-Method": "POST",
                "X-Forwarded-Uri": "/api/v1/remake/jobs/upload",
                "Authorization": f"Bearer {k1['api_key']}",
            },
        ).status_code == 200
        assert anon_c.get(
            "/api/auth/verify",
            headers={
                "X-Forwarded-Method": "POST",
                "X-Forwarded-Uri": "/api/v1/remake/jobs/upload",
                "Authorization": "Bearer rk_invalid_token_123456789",
            },
        ).status_code == 401

        h1 = {"Authorization": f"Bearer {k1['api_key']}"}
        h2 = {"Authorization": f"Bearer {k2['api_key']}"}

        # 3. Acme analyzes and launches a B2B job with external_job_id idempotency
        p_ana = anon_c.post(
            "/api/v1/remake/analyses/upload",
            headers=h1,
            files={"video": ("acme.mp4", b"\x00\x00\x00\x18ftypmp42acme", "video/mp4")},
            data={"title": "Acme Ad"},
        )
        assert p_ana.status_code == 201, p_ana.text
        ana_id = p_ana.json()["id"]
        assert "loki_analysis_id" not in p_ana.json()
        expected_av_url = f"/api/v1/remake/analyses/{ana_id}/people/person_1.jpg"
        assert p_ana.json()["people"][0]["avatar_url"] == expected_av_url
        av_res = anon_c.get(expected_av_url, headers=h1)
        assert av_res.status_code == 200
        assert av_res.headers["content-type"].startswith("image/jpeg")
        assert anon_c.get(expected_av_url, headers=h2).status_code == 404

        bad_se = anon_c.post(
            "/api/v1/remake/jobs/upload",
            headers=h1,
            files=[("ref_images", ("face.jpg", b"\xff\xd8\xff\xe0face", "image/jpeg"))],
            data={"analysis_id": ana_id, "target_person_ids": "person_1", "short_edge": "720"},
        )
        assert bad_se.status_code == 422

        p_job = anon_c.post(
            "/api/v1/remake/jobs/upload",
            headers=h1,
            files=[("ref_images", ("face.jpg", b"\xff\xd8\xff\xe0face", "image/jpeg"))],
            data={
                "analysis_id": ana_id,
                "target_person_ids": "person_1",
                "short_edge": "480",
                "external_job_id": "acme-ext-1",
            },
        )
        assert p_job.status_code == 202, p_job.text
        assert p_job.json()["short_edge"] == 480
        job_id = p_job.json()["job_id"]
        assert p_job.json()["deduplicated"] is False

        # Retry with same external_job_id returns existing deduplicated job
        p_dup = anon_c.post(
            "/api/v1/remake/jobs/upload",
            headers=h1,
            files=[("ref_images", ("face.jpg", b"\xff\xd8\xff\xe0face", "image/jpeg"))],
            data={
                "analysis_id": ana_id,
                "target_person_ids": "person_1",
                "external_job_id": "acme-ext-1",
            },
        )
        assert p_dup.status_code == 202
        assert p_dup.json()["job_id"] == job_id
        assert p_dup.json()["deduplicated"] is True

        # Beta cannot view Acme's analysis or job (404 isolation)
        assert anon_c.get(f"/api/v1/remake/analyses/{ana_id}", headers=h2).status_code == 404
        assert anon_c.get(f"/api/v1/remake/jobs/{job_id}", headers=h2).status_code == 404

        # 4. Simulate completion webhook with factual cost breakdown (unfinalized)
        async def _get_loki_id() -> str:
            j = await app.state.remake.get_job(job_id)
            return str(j["loki_job_id"])

        import asyncio

        loki_jid = asyncio.run(_get_loki_id())
        wh_payload = json.dumps(
            {
                "job_id": loki_jid,
                "external_job_id": job_id,
                "stage": "done",
                "elapsed_sec": 240.0,
                "gpu_active_sec": 195.0,
                "gpu_boot_sec": 24.0,
                "gpu_idle_sec": 0.0,
                "est_cost_usd": 0.51,
                "cost_finalized": False,
                "cost_breakdown": {
                    "gpu_compute_usd": 0.435,
                    "gpu_boot_usd": 0.054,
                    "gpu_idle_usd": 0.0,
                    "cpu_usd": 0.015,
                    "vlm_usd": 0.006,
                    "total_usd": 0.51,
                },
                "gpu_name": "NVIDIA B200",
                "output_mb": 6.2,
            }
        ).encode("utf-8")
        sig = "sha256=" + hmac.new(b"whsec_test_secret", wh_payload, hashlib.sha256).hexdigest()
        assert anon_c.post(
            "/api/webhooks/loki",
            content=wh_payload,
            headers={"X-Loki-Signature": sig, "Content-Type": "application/json"},
        ).status_code == 200

        for _ in range(30):
            pj = anon_c.get(f"/api/v1/remake/jobs/{job_id}", headers=h1).json()
            if pj["stage"] == "done":
                break
            time.sleep(0.05)

        # Partner job status exposes factual cost & telemetry for caller billing
        pj = anon_c.get(f"/api/v1/remake/jobs/{job_id}", headers=h1).json()
        assert pj["stage"] == "done"
        assert pj["error_code"] is None
        assert pj["est_cost_usd"] == 0.51
        assert pj["cost_breakdown"]["total_usd"] == 0.51
        assert pj["cost_finalized"] is False
        dl = anon_c.get(f"/api/v1/remake/jobs/{job_id}/result.mp4", headers=h1)
        assert dl.status_code == 200
        assert dl.content.startswith(b"\x00\x00\x00\x18ftypmp42")

        # 5. Scaledown reconciliation updates cost_finalized & idle tail
        async def _reconcile_test() -> None:
            from datetime import datetime, timedelta
            from src.remake.service import RemakeJobRecord

            async with app.state.remake._session() as session:
                rec = await session.get(RemakeJobRecord, job_id)
                assert rec is not None
                rec.render_done_at = datetime.now() - timedelta(seconds=70)
                await session.commit()

            async def fake_get_job(_ljid: str) -> dict:
                return {
                    "job_id": _ljid,
                    "stage": "done",
                    "gpu_active_sec": 195.0,
                    "gpu_boot_sec": 24.0,
                    "gpu_idle_sec": 60.0,
                    "est_cost_usd": 0.644,
                    "cost_finalized": True,
                    "cost_breakdown": {
                        "gpu_compute_usd": 0.435,
                        "gpu_boot_usd": 0.054,
                        "gpu_idle_usd": 0.134,
                        "cpu_usd": 0.015,
                        "vlm_usd": 0.006,
                        "total_usd": 0.644,
                    },
                }

            fake_loki.get_job = fake_get_job  # type: ignore[method-assign]
            await app.state.remake.poll_active_jobs_once()

        asyncio.run(_reconcile_test())

        pj_final = anon_c.get(f"/api/v1/remake/jobs/{job_id}", headers=h1).json()
        assert pj_final["est_cost_usd"] == 0.644
        assert pj_final["gpu_idle_sec"] == 60.0
        assert pj_final["cost_finalized"] is True

        # 6. Admin QA rating + analytics table with per-company breakdown & filter
        qa_res = admin_c.patch(
            f"/api/remake/jobs/{job_id}/qa",
            json={"qa_rating": 1, "qa_note": "Отличный липсинк"},
        )
        assert qa_res.status_code == 200
        assert qa_res.json()["qa_rating"] == 1

        ana_stats = admin_c.get(f"/api/remake/analytics?days=30&api_key_id={k1['id']}").json()
        assert ana_stats["totals"]["total_jobs"] == 1
        assert ana_stats["totals"]["total_cost_usd"] == 0.644
        assert ana_stats["totals"]["avg_gpu_active_sec"] == 195.0
        assert len(ana_stats["by_client"]) == 1
        assert ana_stats["by_client"][0]["client_name"] == "Acme Corp"
        row = ana_stats["jobs"][0]
        assert row["cost_finalized"] is True
        assert row["cost_breakdown"]["gpu_idle_usd"] == 0.134
        assert row["source_url"]
        assert len(row["ref_urls"]) == 1
        assert row["qa_rating"] == 1

        # 7. Domain 422 errors & failed job status include machine-readable error_code
        too_many_422 = anon_c.post(
            "/api/v1/remake/jobs/upload",
            headers=h1,
            files=[
                ("ref_images", ("f1.jpg", b"\xff\xd8\xff\xe0f1", "image/jpeg")),
                ("ref_images", ("f2.jpg", b"\xff\xd8\xff\xe0f2", "image/jpeg")),
            ],
            data={"analysis_id": ana_id},
        )
        assert too_many_422.status_code == 422
        assert too_many_422.json()["error_code"] == "too_many_refs"

        four_refs_422 = anon_c.post(
            "/api/v1/remake/jobs/upload",
            headers=h1,
            files=[("ref_images", (f"f{i}.jpg", b"\xff\xd8\xff\xe0fx", "image/jpeg")) for i in range(4)],
            data={"analysis_id": ana_id},
        )
        assert four_refs_422.status_code == 422
        assert four_refs_422.json()["error_code"] == "too_many_refs"

        # 0 faces detected -> person_not_found 422
        fake_loki.custom_people = []
        ana0_id = anon_c.post(
            "/api/v1/remake/analyses/upload",
            headers=h1,
            files={"video": ("empty.mp4", b"\x00\x00\x00\x18ftypmp42empty", "video/mp4")},
        ).json()["id"]
        no_face_422 = anon_c.post(
            "/api/v1/remake/jobs/upload",
            headers=h1,
            files=[("ref_images", ("f1.jpg", b"\xff\xd8\xff\xe0f1", "image/jpeg"))],
            data={"analysis_id": ana0_id},
        )
        assert no_face_422.status_code == 422
        assert no_face_422.json()["error_code"] == "person_not_found"
        fake_loki.custom_people = None

        bad_target_422 = anon_c.post(
            "/api/v1/remake/jobs/upload",
            headers=h1,
            files=[("ref_images", ("f1.jpg", b"\xff\xd8\xff\xe0f1", "image/jpeg"))],
            data={"analysis_id": ana_id, "target_person_ids": "person_99"},
        )
        assert bad_target_422.status_code == 422
        assert bad_target_422.json()["error_code"] == "person_not_found"

        # Failed jobs map error -> error_code (moderation & internal_error)
        for idx, (err_text, expected_code) in enumerate(
            [
                ("Content blocked by safety moderation policy", "moderation"),
                ("ComfyUI CUDA OOM while rendering", "internal_error"),
            ]
        ):
            fj = anon_c.post(
                "/api/v1/remake/jobs/upload",
                headers=h1,
                files=[("ref_images", ("face.jpg", b"\xff\xd8\xff\xe0face", "image/jpeg"))],
                data={"analysis_id": ana_id, "target_person_ids": "person_1", "external_job_id": f"fail-{idx}"},
            )
            assert fj.status_code == 202
            f_id = fj.json()["job_id"]
            f_loki_id = asyncio.run(app.state.remake.get_job(f_id))["loki_job_id"]
            wh_fail = json.dumps(
                {"job_id": f_loki_id, "external_job_id": f_id, "stage": "failed", "error": err_text}
            ).encode("utf-8")
            wh_sig = "sha256=" + hmac.new(b"whsec_test_secret", wh_fail, hashlib.sha256).hexdigest()
            assert anon_c.post(
                "/api/webhooks/loki",
                content=wh_fail,
                headers={"X-Loki-Signature": wh_sig, "Content-Type": "application/json"},
            ).status_code == 200
            f_status = anon_c.get(f"/api/v1/remake/jobs/{f_id}", headers=h1).json()
            assert f_status["stage"] == "failed"
            assert f_status["error_code"] == expected_code

        # 8. Deactivating key rejects partner API calls with 401
        assert admin_c.patch(f"/api/remake/api-keys/{k1['id']}", json={"is_active": False}).status_code == 200
        assert anon_c.get(f"/api/v1/remake/jobs/{job_id}", headers=h1).status_code == 401
