"""End-to-end tests for the MCP Streamable HTTP & standalone control plane."""

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
import pytest

from src.accounts.repository import AccountRepository
from src.api.app import create_app
from src.core.settings import Settings
from src.dolphin import cooldowns
from src.engine import scheduler
from src.jobs.runner import JobRunner
from tests.fakes import FakeSession
from tests.test_prompts import FakeLLM


@pytest.fixture(autouse=True)
def fast_scheduler(monkeypatch):
    monkeypatch.setattr(scheduler, "PICK_POLL_INTERVAL", 0.02)
    monkeypatch.setattr(scheduler, "INTER_GENERATION_PAUSE", (0.0, 0.0))


def _make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "_env_file": None,
        "api_token": "test-mcp-secret",
        "auth_required": True,
        "database_url": f"sqlite+aiosqlite:///{tmp_path / 'mcp.sqlite'}",
        "work_dir": tmp_path / "work",
        "storage_dir": tmp_path / "storage",
        "accounts_dir": tmp_path / "accounts",
        "logs_dir": tmp_path / "logs",
    }
    defaults.update(overrides)
    return Settings(**defaults)


def _call_result_json(result) -> Any:
    assert not result.is_error, f"MCP tool returned error: {result.content}"
    if result.structured_content is not None:
        sc = result.structured_content
        if isinstance(sc, dict) and set(sc.keys()) == {"result"}:
            return sc["result"]
        return sc
    text = result.content[0].text
    return json.loads(text)


async def test_mcp_requires_auth_and_restarts_cleanly(tmp_path: Path):
    settings = _make_settings(tmp_path)
    app = create_app(settings)

    for _ in range(2):
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost:8000") as http:
                unauth = await http.post("/api/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "ping"})
                assert unauth.status_code == 401

                authed_http = httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url="http://localhost:8000",
                    headers={"Authorization": "Bearer test-mcp-secret"},
                )
                async with authed_http:
                    async with streamable_http_client("http://localhost:8000/api/mcp", http_client=authed_http) as (
                        read_stream,
                        write_stream,
                    ):
                        async with ClientSession(read_stream, write_stream) as session:
                            await session.initialize()
                            tools = await session.list_tools()
                            tool_names = {t.name for t in tools.tools}
                            assert {
                                "get_system_overview",
                                "get_accounts_status",
                                "get_subscription_limits",
                                "list_platform_users",
                                "update_platform_user",
                                "get_platform_usage",
                                "diagnose_job",
                                "submit_generation_job",
                                "create_job_share_link",
                                "handoff_prompts_to_job",
                                "start_infographics_run",
                                "analyze_avatar_reference",
                                "order_avatar_references",
                                "generate_avatar_angles",
                                "cancel_avatar_angles",
                                "get_reels_overview",
                                "create_reel",
                                "get_montage_options",
                                "create_montage_edit",
                                "get_youtube_overview",
                                "schedule_youtube_upload",
                            } <= tool_names

                            resources = await session.list_resources()
                            assert {"fl://modes", "fl://pipeline"} <= {
                                str(r.uri) for r in resources.resources
                            }
                            templates = await session.list_resource_templates()
                            assert {"fl://jobs/{job_id}", "fl://reels/{reel_id}"} <= {
                                str(t.uri_template) for t in templates.resource_templates
                            }

                            prompts = await session.list_prompts()
                            assert {
                                "ops_health_check",
                                "launch_video_pipeline",
                                "publish_reel_to_youtube",
                                "troubleshoot_job",
                            } <= {p.name for p in prompts.prompts}


async def test_mcp_monitoring_cooldowns_proxies_and_logs(tmp_path: Path):
    settings = _make_settings(tmp_path)
    repo = AccountRepository(settings.accounts_dir)
    acc = repo.create("dolphin-999")
    repo.add_proxies(acc.name, ["10.0.0.1:8080:user:pass", "10.0.0.2:8080:user:pass"])
    (acc.directory / "dead_proxies.txt").write_text("10.0.0.1:8080\n")

    settings.logs_dir.mkdir(parents=True, exist_ok=True)
    (settings.logs_dir / "2026-11-05_01-00-00.log").write_text(
        "2026-11-05 01:00:01.000 | WARNING  | engine:run:10 - account_1 quota Bearer super-secret ya29.tok123\n"
        "2026-11-05 01:00:02.000 | ERROR    | jobs:run:20 - job_abc123 failed on http://u:p@10.0.0.1:8080\n",
        encoding="utf-8",
    )

    cooldowns.mark_cooldown("dolphin-999", "account_1")
    cooldowns.mark_image_cooldown("dolphin-999", "account_1")
    cooldowns.mark_video_denied("dolphin-999", "account_1")

    try:
        app = create_app(settings)
        async with app.router.lifespan_context(app):
            # Also verify `?token=` query-string authentication works end-to-end
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://localhost:8000",
            ) as http:
                async with streamable_http_client(
                    "http://localhost:8000/api/mcp?token=test-mcp-secret",
                    http_client=http,
                ) as (read_stream, write_stream):
                    async with ClientSession(read_stream, write_stream) as session:
                        await session.initialize()

                        acc_status = _call_result_json(await session.call_tool("get_accounts_status", {}))
                        assert acc_status["count"] == 1
                        a0 = acc_status["accounts"][0]
                        assert a0["name"] == "account_1"
                        assert a0["cooldown"] > 0 and a0["image_pause"] > 0 and a0["video_pause"] > 0
                        assert a0["dead_proxy_list"] == ["10.0.0.1:8080"]

                        after_reset = _call_result_json(
                            await session.call_tool(
                                "reset_account_cooldown",
                                {"account_name": "account_1", "kind": "all"},
                            )
                        )
                        assert after_reset["cooldown"] == 0 and after_reset["image_pause"] == 0 and after_reset["video_pause"] == 0

                        after_revive = _call_result_json(
                            await session.call_tool(
                                "revive_account_proxies",
                                {"account_name": "account_1"},
                            )
                        )
                        assert after_revive["dead_proxies"] == 0
                        assert after_revive["dead_proxy_list"] == []

                        logs = _call_result_json(
                            await session.call_tool("tail_server_logs", {"lines": 10})
                        )
                        assert logs["total_matched"] == 2
                        joined = "\n".join(logs["lines"])
                        assert "super-secret" not in joined
                        assert "ya29.tok123" not in joined
                        assert "u:p@" not in joined
                        assert "[REDACTED]" in joined
    finally:
        cooldowns.reset_cooldown("dolphin-999")
        cooldowns.reset_image_cooldown("dolphin-999")
        cooldowns.reset_video_denied("dolphin-999")


async def test_mcp_full_pipeline_project_avatar_prompts_handoff_and_job(tmp_path: Path, monkeypatch):
    settings = _make_settings(tmp_path)
    repo = AccountRepository(settings.accounts_dir)
    repo.create("1")
    filtered_vid = f"{'video prompt number 1 ' * 3}".strip() + ", 35mm grain"
    fake_session = FakeSession("account_1", tmp_path / "scratch", filtered={filtered_vid})
    runner = JobRunner(settings, repo)
    monkeypatch.setattr(runner, "_make_sessions", lambda accounts, strategy: [fake_session])

    app = create_app(settings, runner=runner, llm=FakeLLM())
    avatar_pic = tmp_path / "caesar.png"
    avatar_pic.write_bytes(b"\x89PNG\r\n\x1a\nfake")

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://localhost:8000",
            headers={"Authorization": "Bearer test-mcp-secret"},
        ) as http:
            async with streamable_http_client("http://localhost:8000/api/mcp", http_client=http) as (
                read_stream,
                write_stream,
            ):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()

                    proj = _call_result_json(
                        await session.call_tool(
                            "save_project",
                            {"title": "Римская Империя", "style": "35mm grain"},
                        )
                    )
                    avatar = _call_result_json(
                        await session.call_tool(
                            "save_avatar",
                            {
                                "name": "Цезарь",
                                "appearance": "purple toga, laurel wreath",
                                "local_image_paths": [str(avatar_pic)],
                            },
                        )
                    )
                    tpl = _call_result_json(
                        await session.call_tool(
                            "create_prompt_template",
                            {"brief_text": "Wide cinematic shots of Rome", "title": "Rome Style"},
                        )
                    )
                    run = _call_result_json(
                        await session.call_tool(
                            "start_prompt_generation",
                            {
                                "backend": "builtin",
                                "template_id": tpl["id"],
                                "scenario_text": "The legion marched in 1100.\n\nWinter came early.",
                                "pair_count": 2,
                                "project_id": proj["id"],
                            },
                        )
                    )
                    for _ in range(80):
                        run_info = _call_result_json(
                            await session.call_tool(
                                "get_prompt_run_details",
                                {"run_id": run["id"], "backend": "builtin"},
                            )
                        )
                        if run_info["run"]["state"] in ("done", "failed"):
                            break
                        await asyncio.sleep(0.02)
                    assert run_info["run"]["state"] == "done"

                    job = _call_result_json(
                        await session.call_tool(
                            "handoff_prompts_to_job",
                            {
                                "prompt_run_id": run["id"],
                                "backend": "builtin",
                                "mode": "i2i2v",
                                "avatar_id": avatar["id"],
                            },
                        )
                    )

                    for _ in range(80):
                        details = _call_result_json(
                            await session.call_tool("get_job_details", {"job_id": job["id"]})
                        )
                        if details["job"]["state"] in ("done", "stopped", "failed"):
                            break
                        await asyncio.sleep(0.03)

                    assert details["job"]["state"] == "done"
                    assert details["job"]["progress"]["videos_done"] == 4
                    row_1 = next(r for r in details["rows"] if r["name"] == "1.1")
                    assert "purple toga, laurel wreath" in row_1["image_prompt"]
                    assert row_1["image_prompt"].endswith(", 35mm grain")
                    assert row_1["prompt"].endswith(", 35mm grain")

                    # Also test submit_generation_job with duration + aspect_ratio + list_generation_modes + analyze_avatar_reference
                    modes_catalog = _call_result_json(await session.call_tool("list_generation_modes", {}))
                    t2v_meta = next(m for m in modes_catalog if m["id"] == "t2v")
                    assert t2v_meta["durations"] == [4, 6, 8] and t2v_meta["default_duration"] == 8
                    flash_meta = next(m for m in modes_catalog if m["id"] == "flash_t2v")
                    assert flash_meta["durations"] == [4, 6, 8, 10] and flash_meta["default_duration"] == 10

                    ref_analysis = _call_result_json(
                        await session.call_tool("analyze_avatar_reference", {"file_path": str(avatar_pic)})
                    )
                    assert "recommended_angles" in ref_analysis and ref_analysis["key"].startswith("inputs/")

                    ordered_refs = _call_result_json(
                        await session.call_tool("order_avatar_references", {"image_keys": [ref_analysis["key"]]})
                    )
                    assert ordered_refs["keys"] == [ref_analysis["key"]]

                    custom_job = _call_result_json(
                        await session.call_tool(
                            "submit_generation_job",
                            {
                                "mode": "t2v",
                                "duration": 4,
                                "aspect_ratio": "9:16",
                                "prompts": ["good shot", "video prompt number 1 video prompt number 1 video prompt number 1"],
                                "project_id": proj["id"],
                            },
                        )
                    )
                    assert custom_job["duration"] == 4 and custom_job["aspect_ratio"] == "9:16"
                    for _ in range(80):
                        c_details = _call_result_json(
                            await session.call_tool("get_job_details", {"job_id": custom_job["id"]})
                        )
                        if c_details["job"]["state"] in ("done", "stopped", "failed"):
                            break
                        await asyncio.sleep(0.03)
                    assert "veo_3_1_t2v_lite_4s_low_priority" in fake_session.model_keys
                    assert "9:16" in fake_session.video_aspect_ratios

                    fl2v_meta = next(m for m in modes_catalog if m["id"] == "fl2v")
                    assert fl2v_meta["end_image"] is True and fl2v_meta["requires_frames"] is True
                    end_upload = _call_result_json(
                        await session.call_tool("upload_input_image", {"file_path": str(avatar_pic)})
                    )
                    fl2v_job = _call_result_json(
                        await session.call_tool(
                            "submit_generation_job",
                            {
                                "mode": "fl2v",
                                "duration": 6,
                                "aspect_ratio": "16:9",
                                "prompts": ["orbit camera from frame A to frame B"],
                                "static_image_key": ref_analysis["key"],
                                "end_image_key": end_upload["key"],
                                "project_id": proj["id"],
                            },
                        )
                    )
                    for _ in range(80):
                        fl_details = _call_result_json(
                            await session.call_tool("get_job_details", {"job_id": fl2v_job["id"]})
                        )
                        if fl_details["job"]["state"] in ("done", "stopped", "failed"):
                            break
                        await asyncio.sleep(0.03)
                    assert fl_details["job"]["state"] == "done"
                    assert fl_details["job"]["static_image"] == ref_analysis["key"]
                    assert fl_details["job"]["end_image"] == end_upload["key"]
                    assert "veo_3_1_interpolation_lite_6s_low_priority" in fake_session.model_keys
                    assert any(p is not None for p in fake_session.end_sources)

                    diag = _call_result_json(
                        await session.call_tool("diagnose_job", {"job_id": custom_job["id"]})
                    )
                    assert diag["skipped_count"] == 1
                    assert diag["skipped_rows"][0]["row"] == "2"

                    job_res = await session.read_resource(f"fl://jobs/{job['id']}")
                    assert json.loads(job_res.contents[0].text)["id"] == job["id"]


async def test_mcp_respects_non_admin_user_isolation(tmp_path: Path):
    settings = _make_settings(tmp_path, first_user_admin=False)
    app = create_app(settings)

    async with app.router.lifespan_context(app):
        auth = app.state.auth
        alice, _, alice_token = await auth.login_or_register_google(
            google_sub="sub-alice",
            email="alice@example.com",
            email_verified=True,
            name="Alice",
            picture=None,
        )
        bob, _, bob_token = await auth.login_or_register_google(
            google_sub="sub-bob",
            email="bob@example.com",
            email_verified=True,
            name="Bob",
            picture=None,
        )
        assert alice.role == "user" and bob.role == "user"

        # Alice creates a project via MCP
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://localhost:8000",
            headers={"Authorization": f"Bearer {alice_token}"},
        ) as alice_http:
            async with streamable_http_client("http://localhost:8000/api/mcp", http_client=alice_http) as (rs, ws):
                async with ClientSession(rs, ws) as alice_mcp:
                    await alice_mcp.initialize()
                    alice_proj = _call_result_json(
                        await alice_mcp.call_tool("save_project", {"title": "Alice Secret Video"})
                    )
                    assert alice_proj["title"] == "Alice Secret Video"

                    # Non-admin cannot view Dolphin accounts
                    acc_res = await alice_mcp.call_tool("get_accounts_status", {})
                    assert acc_res.is_error

        # Bob cannot see Alice's project via MCP
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://localhost:8000",
            headers={"Authorization": f"Bearer {bob_token}"},
        ) as bob_http:
            async with streamable_http_client("http://localhost:8000/api/mcp", http_client=bob_http) as (rs, ws):
                async with ClientSession(rs, ws) as bob_mcp:
                    await bob_mcp.initialize()
                    bob_projects = _call_result_json(await bob_mcp.call_tool("list_projects", {}))
                    assert bob_projects == []


async def test_mcp_server_files_only_for_admin(tmp_path: Path):
    """A client's key must not read the server's own files through `*_path` arguments (09.12)."""
    secret = tmp_path / "secret.png"
    secret.write_bytes(b"\x89PNG\r\n\x1a\nnot-for-clients")
    settings = _make_settings(tmp_path, first_user_admin=False)
    app = create_app(settings)

    async with app.router.lifespan_context(app):
        _, _, client_token = await app.state.auth.login_or_register_google(
            google_sub="sub-carol", email="carol@example.com", email_verified=True, name="Carol", picture=None
        )

        async def call(headers: dict[str, str], tool: str, args: dict[str, Any]):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://localhost:8000", headers=headers
            ) as http:
                async with streamable_http_client("http://localhost:8000/api/mcp", http_client=http) as (rs, ws):
                    async with ClientSession(rs, ws) as mcp:
                        await mcp.initialize()
                        return await mcp.call_tool(tool, args)

        client = {"Authorization": f"Bearer {client_token}"}
        for tool, args in (
            ("upload_input_image", {"file_path": str(secret)}),
            ("create_reel", {"title": "x", "source": "file", "script_path": str(secret)}),
            ("create_montage_edit", {"description": "x", "media_paths": [str(secret)]}),
            ("create_montage_infographic", {"file_path": str(secret)}),
            ("save_avatar", {"name": "x", "local_image_paths": [str(secret)]}),
        ):
            res = await call(client, tool, args)
            assert res.is_error, tool
            assert "только администратору" in res.content[0].text, (tool, res.content[0].text)

        service = await call({"Authorization": "Bearer test-mcp-secret"}, "upload_input_image", {"file_path": str(secret)})
        assert _call_result_json(service)["key"].startswith("inputs/")


async def test_stdio_mcp_script_handshake():
    import sys

    script = Path(__file__).resolve().parent.parent / "scripts" / "mcp_server.py"
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(script), "--base-url", "http://127.0.0.1:8000", "--token", "dummy"],
    )
    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            init = await session.initialize()
            assert init.server_info.name == "fl-platform"
            tools = await session.list_tools()
            assert len(tools.tools) >= 25
            modes_res = await session.read_resource("fl://modes")
            modes_data = json.loads(modes_res.contents[0].text)
            assert any(m["id"] == "i2i2v" for m in modes_data)


async def test_personal_mcp_tokens_and_gateway_verify(tmp_path: Path):
    settings = _make_settings(tmp_path, first_user_admin=False)
    app = create_app(settings)

    async with app.router.lifespan_context(app):
        auth = app.state.auth
        alice, _, alice_sess = await auth.login_or_register_google(
            google_sub="sub-alice-tok",
            email="alice-tok@example.com",
            email_verified=True,
            name="Alice",
            picture=None,
        )
        assert alice.role == "user"

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://localhost:8000",
            headers={"Authorization": f"Bearer {alice_sess}"},
        ) as user_http:
            created = await user_http.post("/api/auth/tokens", json={"name": "Antigravity IDE"})
            assert created.status_code == 201
            payload = created.json()
            raw_key = payload["token"]
            token_id = payload["id"]
            assert raw_key.startswith("flk_")
            assert payload["token_prefix"] == raw_key[:12]

            listed = await user_http.get("/api/auth/tokens")
            assert listed.status_code == 200
            items = listed.json()
            assert len(items) == 1
            assert items[0]["id"] == token_id
            assert "token" not in items[0]

            # Caddy forward_auth verification works with flk_...
            verify = await user_http.get("/api/auth/verify", headers={"Authorization": f"Bearer {raw_key}"})
            assert verify.status_code == 200
            assert "X-Fl-Gateway-Auth" in verify.headers

        # Connect over Streamable HTTP using ?token=flk_... query auth (for headerless MCP clients)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://localhost:8000",
        ) as mcp_http:
            async with streamable_http_client(
                f"http://localhost:8000/api/mcp?token={raw_key}",
                http_client=mcp_http,
            ) as (rs, ws):
                async with ClientSession(rs, ws) as mcp_session:
                    await mcp_session.initialize()
                    proj = _call_result_json(
                        await mcp_session.call_tool("save_project", {"title": "Token Project", "style": "noir"})
                    )
                    assert proj["title"] == "Token Project"

        # Revoke the token and verify it is immediately rejected
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://localhost:8000",
            headers={"Authorization": f"Bearer {alice_sess}"},
        ) as user_http:
            revoked = await user_http.delete(f"/api/auth/tokens/{token_id}")
            assert revoked.status_code == 204

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://localhost:8000",
        ) as unauth_http:
            rejected = await unauth_http.post(
                "/api/mcp",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
            )
            assert rejected.status_code == 401


async def test_mcp_studio_limits_admin_and_routing(tmp_path: Path, monkeypatch):
    from src.mcp.client import FlPlatformClient

    calls: list[tuple[str, str, str, Any]] = []
    restrict_admin_upstreams = False

    async def fake_request_raw(
        self,
        method: str,
        path: str,
        *,
        params=None,
        json_body=None,
        data=None,
        files=None,
        caller_headers=None,
        timeout: float = 60.0,
        parse_json: bool = True,
    ):
        service, target_base, use_asgi = self._resolve_target(path)
        calls.append((service, method, path, {"params": params, "json": json_body, "data": data, "files": bool(files)}))
        if use_asgi:
            return await orig_request_raw(
                self,
                method,
                path,
                params=params,
                json_body=json_body,
                data=data,
                files=files,
                caller_headers=caller_headers,
                timeout=timeout,
                parse_json=parse_json,
            )
        from src.mcp.client import PlatformAPIError

        if restrict_admin_upstreams and path in ("/api/limits/status", "/api/youtube/health"):
            raise PlatformAPIError(403, "Admin only", service=service, path=path)

        if path == "/api/reels/health":
            return {"status": "ok", "running": 1}, "application/json"
        if path == "/api/reels/queue":
            return {"parallel": 2, "auto": True, "running": [], "queued": []}, "application/json"
        if path == "/api/reels/options":
            return {"categories": ["ai", "video"], "engines": ["claude"]}, "application/json"
        if path == "/api/reels/voice-sources":
            return [{"id": 12, "title": "Rome"}], "application/json"
        if path == "/api/reels" and method == "GET":
            return [{"id": "r1", "title": "Rome", "status": "done", "stage": "done", "format": "16:9"}], "application/json"
        if path == "/api/reels" and method == "POST":
            return {"id": "r2", "title": json.loads(data["data"])["title"], "status": "queued"}, "application/json"
        if path == "/api/reels/r1":
            return {"id": "r1", "title": "Rome", "status": "done"} if method != "DELETE" else {"ok": True}, "application/json"
        if path == "/api/reels/r1/storyboard":
            return {"shots": [{"n": 1}]}, "application/json"
        if path == "/api/reels/r1/tracks":
            return {"languages": ["EN"]} if method == "GET" else {"started": True}, "application/json"
        if path == "/api/reels/r1/youtube":
            return {"state": "done"} if method == "GET" else {"started": True}, "application/json"
        if path == "/api/reels/r1/shares":
            return {"ok": True, "shares": json_body["shares"]}, "application/json"
        if path == "/api/reels/queue/limits":
            return {"parallel": json_body["parallel"], "auto": json_body["auto"]}, "application/json"
        if path == "/api/reels/epidemic/search":
            return {"kind": params["kind"], "results": [{"id": "trk1"}]}, "application/json"

        if path == "/api/montage/health":
            return {"status": "ok", "worker_online": True, "renderer": True}, "application/json"
        if path == "/api/montage/options":
            return {"types": ["process"], "styles": ["classic"]}, "application/json"
        if path == "/api/montage/queue":
            return {"worker_online": True, "active": []}, "application/json"
        if path == "/api/montage/infographics" and method == "GET":
            return [{"id": "m1", "title": "Chart", "status": "done", "local_removed": "2026-12-02"}], "application/json"
        if path == "/api/montage/infographics" and method == "POST":
            return {"id": "m2", "status": "queued"}, "application/json"
        if path == "/api/montage/infographics/m1":
            return {"id": "m1", "status": "done"}, "application/json"
        if path == "/api/montage/infographics/m1/rerender":
            return {"id": "m1", "status": "queued"}, "application/json"
        if path == "/api/montage/edits" and method == "GET":
            return [{"id": "e1", "title": "Vlog", "status": "done"}], "application/json"
        if path == "/api/montage/edits" and method == "POST":
            return {"id": "e2", "status": "queued"}, "application/json"
        if path == "/api/montage/edits/e1":
            return {"id": "e1", "status": "done"}, "application/json"
        if path == "/api/montage/edits/e1/resume":
            return {"id": "e1", "status": "queued"}, "application/json"

        if path == "/api/youtube/health":
            return {"status": "ok", "worker_online": True, "octo_online": True}, "application/json"
        if path == "/api/youtube/queue":
            return {"parallel": 1, "running": 0, "queued": 0}, "application/json"
        if path == "/api/youtube/queue/limits":
            return {"parallel": json_body["parallel"], "running": 0, "queued": 0}, "application/json"
        if path == "/api/youtube/channels" and method == "GET":
            return [{"id": "ch1", "title": "History Main"}], "application/json"
        if path == "/api/youtube/channels" and method == "POST":
            return {"id": "ch2", "title": json_body["title"]}, "application/json"
        if path == "/api/youtube/octo/profiles":
            return [{"uuid": "u1", "title": "YT 1"}], "application/json"
        if path == "/api/youtube/uploads" and method == "GET":
            return [{"id": "up1", "reel_id": "r1", "status": "queued"}], "application/json"
        if path == "/api/youtube/uploads" and method == "POST":
            return {"id": "up2", "status": "queued"}, "application/json"
        if path == "/api/youtube/uploads/up1/retry":
            return {"id": "up1", "status": "queued"}, "application/json"

        if path == "/api/limits/status":
            return {
                "now": "2026-12-03T00:00:00Z",
                "accounts": [{"id": "footage", "title": "footage", "engine": "claude", "ok": True, "buckets": [{"key": "five", "left": 82.0, "level": "ok"}]}],
            }, "application/json"
        if path == "/api/limits/alerts":
            return [{"rule": "low_quota", "text": "ok"}], "application/json"
        if path == "/api/limits/history":
            return {"points": [{"ts": 1, "used_pct": 18}]}, "application/json"

        return {"status": "ok"}, "application/json"

    orig_request_raw = FlPlatformClient.request_raw
    monkeypatch.setattr(FlPlatformClient, "request_raw", fake_request_raw)

    settings = _make_settings(
        tmp_path,
        frontend_url="https://motionpr.example",
        reels_api_url="http://127.0.0.1:8050",
        montage_api_url="http://127.0.0.1:8060",
        limits_api_url="http://127.0.0.1:8070",
        youtube_api_url="http://127.0.0.1:8080",
    )
    app = create_app(settings)

    # Verify gateway routing logic directly (including /api/admin -> local ASGI when mcp_gateway_url set)
    gw_settings = _make_settings(
        tmp_path,
        mcp_gateway_url="https://motionpr.example",
        reels_api_url="http://127.0.0.1:8050",
        montage_api_url="http://127.0.0.1:8060",
        limits_api_url="http://127.0.0.1:8070",
        youtube_api_url="http://127.0.0.1:8080",
    )
    c = FlPlatformClient(gw_settings, asgi_app=app)
    assert c._resolve_target("/api/reels/health") == ("fl-reel", "http://127.0.0.1:8050", False)
    assert c._resolve_target("/api/montage/options") == ("fl-montage", "http://127.0.0.1:8060", False)
    assert c._resolve_target("/api/limits/status") == ("fl-limits", "http://127.0.0.1:8070", False)
    assert c._resolve_target("/api/youtube/channels") == ("fl-youtube", "http://127.0.0.1:8080", False)
    assert c._resolve_target("/api/admin/users") == ("fl-api", "http://fl-internal.local", True)
    assert c._resolve_target("/api/jobs") == ("fl-api", "https://motionpr.example", False)

    # Create sample media file for create_montage_edit multipart upload
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"ftypmp42" * 4)

    async with app.router.lifespan_context(app):
        auth = app.state.auth
        admin_user, _, admin_sess = await auth.login_or_register_google(
            google_sub="sub-admin", email="admin@example.com", email_verified=True, name="Admin", picture=None
        )
        regular_user, _, _ = await auth.login_or_register_google(
            google_sub="sub-user", email="user@example.com", email_verified=True, name="User", picture=None
        )
        assert admin_user.role == "admin" and regular_user.role == "user"

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://localhost:8000",
            headers={"Authorization": "Bearer test-mcp-secret"},
        ) as http:
            async with streamable_http_client("http://localhost:8000/api/mcp", http_client=http) as (rs, ws):
                async with ClientSession(rs, ws) as session:
                    await session.initialize()

                    # System overview with all 8 upstreams
                    ov = _call_result_json(await session.call_tool("get_system_overview", {}))
                    assert set(ov["upstream_services"].keys()) == {
                        "reels", "montage", "youtube", "limits", "scenario", "prompts", "voice", "footage"
                    }
                    assert ov["upstream_services"]["reels"]["state"] == "online"
                    assert ov["upstream_services"]["limits"]["detail"]["accounts"][0]["id"] == "footage"
                    assert ov["upstream_services"]["limits"]["detail"]["accounts"][0]["buckets"][0]["left"] == 82.0

                    # Non-admin 403 maps cleanly to "restricted"
                    restrict_admin_upstreams = True
                    ov_restricted = _call_result_json(await session.call_tool("get_system_overview", {}))
                    assert ov_restricted["upstream_services"]["limits"]["state"] == "restricted"
                    assert ov_restricted["upstream_services"]["youtube"]["state"] == "restricted"
                    restrict_admin_upstreams = False

                    # fl-limits & admin ACL tools
                    lim = _call_result_json(await session.call_tool("get_subscription_limits", {}))
                    assert lim["alerts"][0]["rule"] == "low_quota"
                    hist = _call_result_json(
                        await session.call_tool("get_subscription_limit_history", {"account": "footage", "bucket": "5h"})
                    )
                    assert hist["points"][0]["used_pct"] == 18

                    users = _call_result_json(await session.call_tool("list_platform_users", {}))
                    assert users["count"] == 2
                    patched = _call_result_json(
                        await session.call_tool(
                            "update_platform_user",
                            {"user_id": regular_user.id, "allowed_tabs": ["videos", "edit"], "tab_limits": {"videos": 3}},
                        )
                    )
                    assert patched["allowed_tabs"] == ["videos", "edit"]
                    assert patched["tab_limits"] == {"videos": 3}
                    cleared = _call_result_json(
                        await session.call_tool(
                            "update_platform_user",
                            {"user_id": regular_user.id, "clear_allowed_tabs": True},
                        )
                    )
                    assert cleared["allowed_tabs"] is None
                    usage = _call_result_json(await session.call_tool("get_platform_usage", {"days": 7}))
                    assert usage["days"] == 7

                    # Share link tool against real local /api/jobs
                    created_job = _call_result_json(
                        await session.call_tool(
                            "submit_generation_job",
                            {"mode": "t2v", "prompts": ["ancient galley on rough sea"]},
                        )
                    )
                    share = _call_result_json(
                        await session.call_tool("create_job_share_link", {"job_id": created_job["id"], "kind": "video"})
                    )
                    assert f"/api/jobs/{created_job['id']}/zip/shared" in share["url"]
                    assert share["days"] == 7
                    assert share["full_url"].startswith("https://motionpr.example/api/jobs/")

                    # fl-reel tools + resource
                    reels_ov = _call_result_json(await session.call_tool("get_reels_overview", {}))
                    assert reels_ov["queue"]["auto"] is True
                    reels_list = _call_result_json(await session.call_tool("list_reels", {}))
                    assert reels_list["items"][0]["id"] == "r1"
                    reel_det = _call_result_json(
                        await session.call_tool(
                            "get_reel_details",
                            {"reel_id": "r1", "include_storyboard": True, "include_tracks": True, "include_youtube": True},
                        )
                    )
                    assert reel_det["storyboard"]["shots"][0]["n"] == 1
                    created_reel = _call_result_json(
                        await session.call_tool("create_reel", {"title": "Carthage", "source": "voice", "voice_job": 12})
                    )
                    assert created_reel["id"] == "r2"
                    _call_result_json(
                        await session.call_tool("update_reel_shares", {"reel_id": "r1", "shares": {"ai": 50, "video": 50}})
                    )
                    _call_result_json(
                        await session.call_tool("manage_reel_outputs", {"reel_id": "r1", "action": "build_tracks"})
                    )
                    _call_result_json(await session.call_tool("set_reels_queue_limits", {"parallel": 2, "auto": False}))
                    ep = _call_result_json(await session.call_tool("search_epidemic_audio", {"query": "epic drums"}))
                    assert ep["results"][0]["id"] == "trk1"
                    reel_res = await session.read_resource("fl://reels/r1")
                    assert json.loads(reel_res.contents[0].text)["id"] == "r1"

                    # fl-montage tools
                    m_opts = _call_result_json(await session.call_tool("get_montage_options", {}))
                    assert m_opts["queue"]["worker_online"] is True
                    m_info = _call_result_json(await session.call_tool("list_montage_infographics", {}))
                    assert m_info["items"][0]["local_removed"] == "2026-12-02"
                    _call_result_json(
                        await session.call_tool("create_montage_infographic", {"title": "Steps", "text": "A -> B -> C"})
                    )
                    _call_result_json(
                        await session.call_tool(
                            "control_montage_infographic",
                            {"job_id": "m1", "action": "rerender", "changes": {"palette": "crimson"}},
                        )
                    )
                    assert _call_result_json(await session.call_tool("list_montage_edits", {}))["items"][0]["id"] == "e1"
                    e_new = _call_result_json(
                        await session.call_tool(
                            "create_montage_edit",
                            {"description": "Fast reel cut", "media_paths": [str(clip)], "format": "9:16"},
                        )
                    )
                    assert e_new["id"] == "e2"
                    _call_result_json(
                        await session.call_tool("control_montage_edit", {"job_id": "e1", "action": "resume", "again": True})
                    )

                    # auto-youtube tools
                    yt_ov = _call_result_json(await session.call_tool("get_youtube_overview", {}))
                    assert yt_ov["channels"][0]["id"] == "ch1"
                    assert _call_result_json(await session.call_tool("list_youtube_octo_profiles", {}))[0]["uuid"] == "u1"
                    ch_new = _call_result_json(
                        await session.call_tool(
                            "manage_youtube_channel",
                            {"action": "create", "title": "History ES", "octo_uuid": "u1"},
                        )
                    )
                    assert ch_new["id"] == "ch2"
                    assert _call_result_json(await session.call_tool("list_youtube_uploads", {}))["uploads"][0]["id"] == "up1"
                    up_new = _call_result_json(
                        await session.call_tool(
                            "schedule_youtube_upload",
                            {"reel_id": "r1", "channel_id": "ch1", "schedule_date": "2026-12-05"},
                        )
                    )
                    assert up_new["id"] == "up2"
                    _call_result_json(
                        await session.call_tool("control_youtube_upload", {"upload_id": "up1", "action": "retry"})
                    )
                    lim_res = _call_result_json(await session.call_tool("set_youtube_queue_limits", {"parallel": 2}))
                    assert lim_res["parallel"] == 2

