from pathlib import Path

from fastapi.testclient import TestClient

from src.api.app import create_app
from tests.test_auth import _mailer, _register_and_verify, _settings


def test_tab_permissions_acl_direct_and_gateway(tmp_path: Path):
    mailer, outbox = _mailer()
    app = create_app(_settings(tmp_path), mailer=mailer)

    with TestClient(app) as admin_c, TestClient(app) as bob_c:
        admin = _register_and_verify(
            admin_c,
            outbox,
            username="root_admin",
            email="admin@example.com",
            password="admin-password-1",
        )
        bob = _register_and_verify(
            bob_c,
            outbox,
            username="bob_editor",
            email="bob@example.com",
            password="bob-password-1",
        )
        assert admin["allowed_tabs"] is None
        assert bob["allowed_tabs"] is None

        # Default user (`allowed_tabs=None`) can access standard tabs via direct & gateway verify, but not admin-only limits
        assert bob_c.get("/api/projects").status_code == 200
        assert bob_c.get("/api/auth/verify", headers={"X-Forwarded-Uri": "/api/reels"}).status_code == 200
        assert bob_c.get("/api/auth/verify", headers={"X-Forwarded-Uri": "/api/limits/status"}).status_code == 403

        # Admin restricts Bob to ["videos", "voice"]
        patch = admin_c.patch(
            f"/api/admin/users/{bob['id']}",
            json={"allowed_tabs": ["videos", "voice"]},
        )
        assert patch.status_code == 200
        assert patch.json()["allowed_tabs"] == ["videos", "voice"]
        assert bob_c.get("/api/auth/me").json()["allowed_tabs"] == ["videos", "voice"]

        # Allowed gateway routes succeed
        assert bob_c.get("/api/auth/verify", headers={"X-Forwarded-Uri": "/api/reels"}).status_code == 200
        assert bob_c.get("/api/auth/verify", headers={"X-Forwarded-Uri": "/api/youtube/uploads"}).status_code == 403  # только админам
        assert bob_c.get("/api/auth/verify", headers={"X-Forwarded-Uri": "/api/voice/jobs"}).status_code == 200

        # Disallowed gateway & direct routes return 403
        for blocked_uri in (
            "/api/footage/projects",
            "/api/scenario/projects?light=1",
            "/api/prompts/projects",
            "/api/montage/edits",
            "/api/limits/status",
            "/api/jobs",
            # the same routes with an encoded letter or a doubled slash: Caddy and the module still serve them (10.12)
            "/api/%79outube/uploads",
            "/api/%66ootage/projects",
            "/api/%6Aobs",
            "//api/jobs",
            "/api/%6Cimits/status",
        ):
            res = bob_c.get("/api/auth/verify", headers={"X-Forwarded-Uri": blocked_uri})
            assert res.status_code == 403, f"expected 403 for {blocked_uri}, got {res.status_code}"

        assert bob_c.get("/api/infographics/runs").status_code == 403
        assert bob_c.get("/api/projects").status_code == 200  # проекты фильтруют и «Ролики»

        # Shared upload endpoint stays available for account avatars
        up = bob_c.post("/api/uploads", files={"file": ("avatar.png", b"pngdata")})
        assert up.status_code == 200

        # Shared /api/scenario/options allows either script or analytics, while projects vs analytics are separated
        assert (
            admin_c.patch(f"/api/admin/users/{bob['id']}", json={"allowed_tabs": ["analytics"]}).status_code == 200
        )
        assert (
            bob_c.get("/api/auth/verify", headers={"X-Forwarded-Method": "GET", "X-Forwarded-Uri": "/api/scenario/options"})
            .status_code
            == 200
        )
        assert (
            bob_c.get(
                "/api/auth/verify",
                headers={"X-Forwarded-Method": "POST", "X-Forwarded-Uri": "/api/scenario/analytics"},
            ).status_code
            == 200
        )
        assert (
            bob_c.get(
                "/api/auth/verify",
                headers={"X-Forwarded-Method": "POST", "X-Forwarded-Uri": "/api/scenario/projects"},
            ).status_code
            == 403
        )

        # Partial admin PATCH omitting allowed_tabs preserves existing allowed_tabs; explicit null resets full access
        p2 = admin_c.patch(f"/api/admin/users/{bob['id']}", json={"is_active": True})
        assert p2.status_code == 200 and p2.json()["allowed_tabs"] == ["analytics"]
        p3 = admin_c.patch(f"/api/admin/users/{bob['id']}", json={"allowed_tabs": None})
        assert p3.status_code == 200 and p3.json()["allowed_tabs"] is None
        assert bob_c.get("/api/projects").status_code == 200


def test_reels_tab_covers_new_reel_wizard(tmp_path: Path):
    """Клиент только с «Роликами» и «Монтажом»: мастер «Нового ролика» берёт ниши «Сценария», профили и голоса
    «Озвучки», аватары (и создаёт свои), настройки «Поиска видео» и «Монтажа» — без вкладок этих модулей; запуски
    модулей и очередь роликов сервера ему закрыты."""
    mailer, outbox = _mailer()
    app = create_app(_settings(tmp_path), mailer=mailer)
    with TestClient(app) as admin_c, TestClient(app) as cli_c:
        _register_and_verify(admin_c, outbox, username="root_admin", email="admin@example.com", password="admin-password-1")
        cli = _register_and_verify(cli_c, outbox, username="client_one", email="c@example.com", password="client-password-1")
        assert admin_c.patch(f"/api/admin/users/{cli['id']}", json={"allowed_tabs": ["videos", "edit"]}).status_code == 200

        def code(method: str, uri: str) -> int:
            return cli_c.get("/api/auth/verify", headers={"X-Forwarded-Method": method, "X-Forwarded-Uri": uri}).status_code

        allowed = [
            ("GET", "/api/scenario/niches"), ("GET", "/api/scenario/options"), ("POST", "/api/scenario/niches"),
            ("POST", "/api/scenario/niches/rim/notes"), ("DELETE", "/api/scenario/niches/rim"),
            ("GET", "/api/voice/profiles"), ("POST", "/api/voice/profiles"), ("PATCH", "/api/voice/profiles/p1"),
            ("DELETE", "/api/voice/profiles/p9"), ("GET", "/api/voice/voices"), ("GET", "/api/voice/voices/v1/sample"),
            ("GET", "/api/voice/languages?profile_id=p1"), ("GET", "/api/voice/models"),
            ("GET", "/api/avatars"), ("GET", "/api/footage/options"), ("GET", "/api/montage/options"),
            ("GET", "/api/reels/queue"), ("POST", "/api/reels"), ("GET", "/api/projects"),
            ("POST", "/api/avatars"), ("PATCH", "/api/avatars/a1"), ("POST", "/api/avatars/generate"),
            ("POST", "/api/avatars/analyze-reference"), ("POST", "/api/avatars/a1/angles"),
        ]
        for m, uri in allowed:
            assert code(m, uri) == 200, f"{m} {uri}"
        allowed_info = [("GET", "/api/montage/infographics?light=1"), ("POST", "/api/montage/infographics")]
        for m, uri in allowed_info:
            assert code(m, uri) == 200, f"{m} {uri}"   # «Инфографика» на странице «Монтаж»
        blocked = [
            ("GET", "/api/infographics/runs"), ("GET", "/api/youtube/uploads"), ("POST", "/api/youtube/uploads"),
            ("GET", "/api/youtube/octo/profiles"),
            ("GET", "/api/scenario/projects"), ("POST", "/api/scenario/projects"), ("POST", "/api/voice/voices"),
            ("POST", "/api/voice/voices/check"), ("GET", "/api/voice/jobs"), ("POST", "/api/voice/jobs"),
            ("GET", "/api/footage/projects"), ("POST", "/api/footage/projects"),
            ("PUT", "/api/reels/queue/limits"), ("GET", "/api/prompts/projects"), ("GET", "/api/jobs"),
        ]
        for m, uri in blocked:
            assert code(m, uri) == 403, f"{m} {uri}"
        # «Монтаж» без «Роликов» не получает их доступ к «Сценарию» и «Озвучке»
        assert admin_c.patch(f"/api/admin/users/{cli['id']}", json={"allowed_tabs": ["edit"]}).status_code == 200
        assert code("GET", "/api/scenario/niches") == 403 and code("GET", "/api/voice/profiles") == 403
        assert code("POST", "/api/avatars/generate") == 403
        assert code("GET", "/api/projects") == 200
        # админ меняет очередь роликов
        assert admin_c.get("/api/auth/verify", headers={"X-Forwarded-Method": "PUT",
                                                         "X-Forwarded-Uri": "/api/reels/queue/limits"}).status_code == 200


def test_daily_limits_usage_tracking_and_admin_bypass(tmp_path: Path):
    mailer, outbox = _mailer()
    app = create_app(_settings(tmp_path), mailer=mailer)

    with TestClient(app) as admin_c, TestClient(app) as worker_c:
        admin = _register_and_verify(
            admin_c,
            outbox,
            username="admin_main",
            email="admin@example.com",
            password="admin-password-1",
        )
        worker = _register_and_verify(
            worker_c,
            outbox,
            username="editor_kate",
            email="kate@example.com",
            password="kate-password-1",
        )

        # Set allowed_tabs + daily launch quota on videos
        res = admin_c.patch(
            f"/api/admin/users/{worker['id']}",
            json={"allowed_tabs": ["videos", "generations", "docs"], "tab_limits": {"videos": 2}},
        )
        assert res.status_code == 200
        assert res.json()["tab_limits"] == {"videos": 2}
        assert worker_c.get("/api/auth/me").json()["tab_limits"] == {"videos": 2}

        # Non-launch read + mutation on videos do NOT consume launch quota
        assert (
            worker_c.get("/api/auth/verify", headers={"X-Forwarded-Method": "GET", "X-Forwarded-Uri": "/api/reels"})
            .status_code
            == 200
        )
        assert (
            worker_c.get(
                "/api/auth/verify",
                headers={"X-Forwarded-Method": "PATCH", "X-Forwarded-Uri": "/api/reels/r1"},
            ).status_code
            == 200
        )

        # 2 launches allowed, 3rd returns 429
        for _ in range(2):
            r = worker_c.get(
                "/api/auth/verify",
                headers={"X-Forwarded-Method": "POST", "X-Forwarded-Uri": "/api/reels"},
            )
            assert r.status_code == 200

        # «Продолжить» у своего ролика — не новое видео: лимит не тратит и не упирается в него
        resumed = worker_c.get(
            "/api/auth/verify",
            headers={"X-Forwarded-Method": "POST", "X-Forwarded-Uri": "/api/reels/r1/resume"},
        )
        assert resumed.status_code == 200
        blocked = worker_c.get(
            "/api/auth/verify",
            headers={"X-Forwarded-Method": "POST", "X-Forwarded-Uri": "/api/reels"},
        )
        assert blocked.status_code == 429
        assert "лимит" in blocked.json()["detail"].lower()

        # Direct Flow job launch increments generations
        proj = worker_c.post("/api/projects", json={"title": "Канал 1"}).json()
        job = worker_c.post(
            "/api/jobs",
            json={"mode": "t2v", "project_id": proj["id"], "rows": [{"name": "1", "prompt": "city"}]},
        )
        assert job.status_code == 201

        # Verify /api/admin/tabs and /api/admin/usage (flushing buffered reads automatically)
        tabs = admin_c.get("/api/admin/tabs")
        assert tabs.status_code == 200
        assert any(t["id"] == "videos" for t in tabs.json())

        report = admin_c.get("/api/admin/usage?days=7")
        assert report.status_code == 200
        body = report.json()
        assert body["totals"]["active_users"] >= 1
        assert body["totals"]["launches"] == 3  # 2 videos + 1 generations
        assert body["totals"]["mutations"] == 3  # 1 PUT reels queue + 1 POST resume + 1 POST projects
        assert body["totals"]["limit_hits"] == 1
        assert body["totals"]["requests"] >= 6  # includes buffered GET /api/reels + mutations + launches

        kate_row = next(u for u in body["users"] if u["user_id"] == worker["id"])
        assert kate_row["launches"] == 3
        assert kate_row["launches_today"] == 3
        assert kate_row["limit_hits"] == 1
        assert kate_row["last_active_at"] is not None
        videos_entry = next(b for b in kate_row["by_tab"] if b["tab"] == "videos")
        assert videos_entry["launches"] == 2 and videos_entry["limit"] == 2

        # Filterable event log
        filtered = admin_c.get(f"/api/admin/usage?days=7&user_id={worker['id']}&tab=videos").json()
        kinds = [e["kind"] for e in filtered["recent"]]
        assert "limit_hit" in kinds and "launch" in kinds and "mutation" in kinds
        assert all(e["tab"] == "videos" and e["user_id"] == worker["id"] for e in filtered["recent"])

        # /api/admin/users exposes launches_today, launches_7d, last_active_at
        users_list = admin_c.get("/api/admin/users").json()
        kate_admin = next(u for u in users_list if u["id"] == worker["id"])
        assert kate_admin["launches_today"] == 3
        assert kate_admin["launches_7d"] == 3
        assert kate_admin["last_active_at"] is not None

        # Promote worker to admin -> restrictions and limits bypassed automatically
        promoted = admin_c.patch(f"/api/admin/users/{worker['id']}", json={"role": "admin"}).json()
        assert promoted["role"] == "admin"
        assert promoted["allowed_tabs"] is None and promoted["tab_limits"] == {}
        assert worker_c.get("/api/auth/verify", headers={"X-Forwarded-Uri": "/api/limits/status"}).status_code == 200
        assert (
            worker_c.get(
                "/api/auth/verify",
                headers={"X-Forwarded-Method": "POST", "X-Forwarded-Uri": "/api/reels"},
            ).status_code
            == 200
        )

        # Admin non-access check
        assert worker_c.get(f"/api/admin/users/{admin['id']}").status_code in (404, 405)


def test_new_clients_get_default_tabs_and_gateway_marks_team(tmp_path: Path):
    """DEFAULT_USER_TABS=videos,edit: первый (админ) — все вкладки, новый пользователь — только «Ролики» и «Монтаж»;
    verify подписывает `team` — модули по нему показывают клиенту только его записи."""
    from src.auth.service import verify_oauth_state

    mailer, outbox = _mailer()
    app = create_app(_settings(tmp_path, default_user_tabs=["videos", "edit"], default_user_tab_limits="videos=5",
                               auth_secret="s3cret"), mailer=mailer)
    with TestClient(app) as admin_c, TestClient(app) as cli_c:
        admin = _register_and_verify(admin_c, outbox, username="root_admin", email="admin@example.com", password="admin-password-1")
        cli = _register_and_verify(cli_c, outbox, username="client_one", email="c@example.com", password="client-password-1")
        assert admin["role"] == "admin" and admin["allowed_tabs"] is None
        assert cli["role"] == "user" and cli["allowed_tabs"] == ["videos", "edit"]
        # DEFAULT_USER_TAB_LIMITS=videos=5 — новый клиент получает дневной лимит, админ — нет
        assert cli["tab_limits"] == {"videos": 5} and admin["tab_limits"] == {}

        def gw(c: TestClient) -> dict:
            r = c.get("/api/auth/verify", headers={"X-Forwarded-Method": "GET", "X-Forwarded-Uri": "/api/reels"})
            assert r.status_code == 200
            return verify_oauth_state(r.headers["X-Fl-Gateway-Auth"], "s3cret")

        assert gw(admin_c)["team"] is True
        g = gw(cli_c)
        assert g["team"] is False and g["uid"] == cli["id"] and g["role"] == "user"
        # админ открыл клиенту все вкладки — он команда
        assert admin_c.patch(f"/api/admin/users/{cli['id']}", json={"allowed_tabs": None}).status_code == 200
        assert gw(cli_c)["team"] is True


def test_montage_upload_pieces_and_relay_are_not_actions():
    from src.auth.permissions import classify_request

    assert classify_request("PUT", "/api/montage/edits/uploads/abc?offset=0").kind == "read"
    assert classify_request("POST", "/api/montage/edits/uploads").kind == "read"
    assert classify_request("PUT", "/api/montage/edits/relay/uploads/abc?offset=0").kind == "read"
    assert classify_request("POST", "/api/montage/edits/relay/report").kind == "read"
    start = classify_request("POST", "/api/montage/edits/relay/start")
    assert start.kind == "launch" and start.tab == "edit" and start.required_any == ("edit",)
    assert classify_request("POST", "/api/montage/edits").kind == "launch"


def test_montage_infographics_count_in_the_edit_tab():
    """09.12: запуск инфографики fl-montage — вкладка «edit» (лимит «Монтажа своих файлов»), карточки fl-api — «graphics»."""
    from src.auth.permissions import classify_request

    info = classify_request("POST", "/api/montage/infographics")
    assert (info.tab, info.kind, info.action) == ("edit", "launch", "Инфографика")
    assert set(info.required_any) == {"graphics", "edit"}
    cards = classify_request("POST", "/api/infographics/runs")
    assert (cards.tab, cards.kind, cards.action) == ("graphics", "launch", "Карточки")


def test_classify_request_sees_through_encoded_paths():
    """An encoded or padded path must get the policy of the route the module will actually serve (10.12: Caddy matches
    the decoded path, the module decodes it too — `/api/%79outube/channels` was «ignore» and passed for anyone)."""
    from src.auth.permissions import classify_request

    plain = classify_request("GET", "/api/youtube/channels")
    assert plain.admin_only and plain.required_any == ("videos",)
    for uri in ("/api/%79outube/channels", "/api/youtube/%63hannels", "//api/youtube/channels", "/api//youtube/channels",
                "/api/./youtube/channels", "/api/reels/../youtube/channels", "/api/youtube/channels/",
                "/api%2Fyoutube/channels", "/api\\youtube/channels", "/api/%79outube/channels?x=1#frag"):
        got = classify_request("GET", uri)
        assert (got.kind, got.required_any, got.admin_only) == (plain.kind, plain.required_any, plain.admin_only), uri

    assert classify_request("GET", "/api/%6Aobs").required_any == ("generations",)
    assert classify_request("GET", "/api/%76oice/jobs").required_any == ("voice",)
    assert classify_request("PUT", "/api/reels/queue/%6Cimits").admin_only
    assert classify_request("GET", "/api/%6Cimits/quotas").admin_only
    assert classify_request("POST", "/api/%72eels").kind == classify_request("POST", "/api/reels").kind == "launch"
    # a query that only looks like a path, and an absolute URL, are still read right
    assert classify_request("GET", "/api/auth/session?next=/api/youtube/channels").kind == "ignore"
    assert classify_request("GET", "https://motionpr.org/api/jobs?limit=5").required_any == ("generations",)
    # decoded once, like the upstream: a doubly encoded letter stays encoded there and matches no route
    assert classify_request("GET", "/api/%2579outube/channels").kind == "ignore"

