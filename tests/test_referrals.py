import re
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from fastapi.testclient import TestClient

from src.api.app import create_app
from src.auth.mailer import EmailMessage, ResendMailer
from src.core.settings import Settings


def _settings(tmp_path: Path, **extra) -> Settings:
    return Settings(
        _env_file=None,
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'db.sqlite'}",
        work_dir=tmp_path / "work",
        storage_dir=tmp_path / "storage",
        accounts_dir=tmp_path / "accounts",
        frontend_url="https://motionpr.org",
        **extra,
    )


def _mailer() -> tuple[ResendMailer, list[EmailMessage]]:
    outbox: list[EmailMessage] = []

    async def capture(msg: EmailMessage) -> None:
        outbox.append(msg)

    return ResendMailer(sender=capture), outbox


def _register_and_verify(
    client: TestClient,
    outbox: list[EmailMessage],
    *,
    username: str,
    email: str,
    password: str,
    ref_code: str | None = None,
) -> dict:
    payload: dict = {"username": username, "email": email, "password": password}
    if ref_code is not None:
        payload["ref_code"] = ref_code
    reg = client.post("/api/auth/register", json=payload)
    assert reg.status_code == 202, reg.text
    m = re.search(r"\b(\d{6})\b", outbox[-1].text)
    assert m is not None
    ver = client.post("/api/auth/email/verify/confirm", json={"email": email, "code": m.group(1)})
    assert ver.status_code == 200, ver.text
    return ver.json()


def test_personal_referral_25_percent_tokens_and_admin_crud(tmp_path: Path):
    mailer, outbox = _mailer()
    app = create_app(_settings(tmp_path), mailer=mailer)

    with TestClient(app) as admin_c, TestClient(app) as alice_c, TestClient(app) as bob_c:
        # 1. First user becomes admin
        admin_user = _register_and_verify(
            admin_c, outbox, username="boss", email="boss@example.com", password="password123"
        )
        assert admin_user["role"] == "admin"
        assert admin_user["credits_balance"] == 0.0

        # 2. Regular user Alice registers & gets her personal referral link (25%)
        alice = _register_and_verify(
            alice_c, outbox, username="alice", email="alice@example.com", password="password123"
        )
        assert alice["role"] == "user"
        ref_res = alice_c.get("/api/auth/referral")
        assert ref_res.status_code == 200, ref_res.text
        ref_data = ref_res.json()
        assert ref_data["commission_pct"] == 25
        assert ref_data["signup_bonus"] == 50.0
        assert ref_data["invited_count"] == 0
        assert ref_data["total_earned"] == 0.0
        assert ref_data["url"] == f"https://motionpr.org/register?ref={ref_data['code']}"

        # Calling /api/auth/referral again is idempotent (same code)
        assert alice_c.get("/api/auth/referral").json()["code"] == ref_data["code"]

        # 3. Bob signs up with Alice's ref code
        bob = _register_and_verify(
            bob_c,
            outbox,
            username="bob",
            email="bob@example.com",
            password="password123",
            ref_code=ref_data["code"],
        )
        assert bob["credits_balance"] == 50.0

        # Alice sees invited_count == 1
        assert alice_c.get("/api/auth/referral").json()["invited_count"] == 1

        # 4. Admin grants Bob 100 tokens -> Alice automatically receives 25 tokens (25%)
        grant = admin_c.post(
            f"/api/admin/users/{bob['id']}/credits",
            json={"amount": 100, "reason": "Оплата тарифа Pro", "trigger_referral": True},
        )
        assert grant.status_code == 200, grant.text
        g = grant.json()
        assert g["credits_balance"] == 150.0
        assert g["referral_awarded"] == {
            "referrer_id": alice["id"],
            "referrer_username": "alice",
            "tokens_awarded": 25.0,
            "commission_pct": 25,
        }

        # Verify Alice's balance & earnings ledger
        alice_me = alice_c.get("/api/auth/me").json()
        assert alice_me["credits_balance"] == 25.0
        alice_ref = alice_c.get("/api/auth/referral").json()
        assert alice_ref["total_earned"] == 25.0
        assert len(alice_ref["earnings"]) == 1
        assert alice_ref["earnings"][0]["referred_username"] == "bob"
        assert alice_ref["earnings"][0]["tokens_awarded"] == 25.0

        # 5. Admin grants Bob 40 tokens with trigger_referral=False -> Alice stays at 25.0
        grant2 = admin_c.post(
            f"/api/admin/users/{bob['id']}/credits",
            json={"amount": 40, "reason": "Ручная корректировка", "trigger_referral": False},
        )
        assert grant2.status_code == 200
        assert grant2.json()["credits_balance"] == 190.0
        assert grant2.json()["referral_awarded"] is None
        assert alice_c.get("/api/auth/me").json()["credits_balance"] == 25.0

        # 6. Admin overview shows links + earnings + totals
        ov = admin_c.get("/api/admin/referrals")
        assert ov.status_code == 200, ov.text
        ov_data = ov.json()
        assert ov_data["stats"]["total_invited"] == 1
        assert ov_data["stats"]["total_tokens_awarded"] == 25.0
        assert len(ov_data["earnings"]) == 1


def test_admin_invite_link_tabs_signup_bonus_and_max_uses(tmp_path: Path):
    mailer, outbox = _mailer()
    app = create_app(_settings(tmp_path), mailer=mailer)

    with TestClient(app) as admin_c, TestClient(app) as u1_c, TestClient(app) as u2_c:
        _register_and_verify(admin_c, outbox, username="boss", email="boss@example.com", password="password123")

        # Admin creates a named invite link with custom tabs, 50 signup bonus, max 1 use
        created = admin_c.post(
            "/api/admin/referrals",
            json={
                "label": "VIP инвайт",
                "code": "vip-beta",
                "commission_pct": 25,
                "signup_bonus": 50,
                "allowed_tabs": ["videos", "edit"],
                "max_uses": 1,
                "enabled": True,
            },
        )
        assert created.status_code == 201, created.text
        link = created.json()
        assert link["code"] == "vip-beta"
        assert link["allowed_tabs"] == ["videos", "edit"]
        assert link["signup_bonus"] == 50.0
        assert link["max_uses"] == 1

        # First user uses vip-beta -> gets 50 bonus credits and custom tabs
        u1 = _register_and_verify(
            u1_c,
            outbox,
            username="firstvip",
            email="vip1@example.com",
            password="password123",
            ref_code="vip-beta",
        )
        assert u1["credits_balance"] == 50.0
        assert u1["allowed_tabs"] == ["videos", "edit"]

        # Second user tries same link -> max_uses=1 already reached -> registration succeeds, but NO bonus
        u2 = _register_and_verify(
            u2_c,
            outbox,
            username="secondvip",
            email="vip2@example.com",
            password="password123",
            ref_code="vip-beta",
        )
        assert u2["credits_balance"] == 0.0

        # Admin patches link & deletes it
        patched = admin_c.patch(
            f"/api/admin/referrals/{link['id']}",
            json={"enabled": False, "commission_pct": 30, "max_uses": 5},
        )
        assert patched.status_code == 200
        assert patched.json()["enabled"] is False
        assert patched.json()["commission_pct"] == 30
        assert patched.json()["max_uses"] == 5

        deleted = admin_c.delete(f"/api/admin/referrals/{link['id']}")
        assert deleted.status_code == 204


def test_google_oauth_preserves_ref_code(tmp_path: Path):
    mailer, outbox = _mailer()
    app = create_app(
        _settings(tmp_path, google_client_id="cid", google_client_secret="csec"),
        mailer=mailer,
    )

    with TestClient(app) as admin_c, TestClient(app) as g_c:
        admin = _register_and_verify(
            admin_c, outbox, username="boss", email="boss@example.com", password="password123"
        )
        my_ref = admin_c.get("/api/auth/referral").json()

        async def fake_exchange(code, verifier, redirect_uri, settings):
            return {
                "sub": "google-sub-999",
                "email": "guser@example.com",
                "email_verified": True,
                "name": "G User",
            }

        app.state.google_exchanger = fake_exchange

        start = g_c.get(f"/api/auth/google/start?ref={my_ref['code']}", follow_redirects=False)
        assert start.status_code == 302
        qs = parse_qs(urlparse(start.headers["location"]).query)
        state = qs["state"][0]

        cb = g_c.get(f"/api/auth/google/callback?code=ok&state={state}", follow_redirects=False)
        assert cb.status_code == 302

        g_me = g_c.get("/api/auth/me").json()
        # Grant 200 tokens to Google user -> admin gets 50 tokens (25%)
        grant = admin_c.post(
            f"/api/admin/users/{g_me['id']}/credits",
            json={"amount": 200, "reason": "Google user topup", "trigger_referral": True},
        )
        assert grant.status_code == 200
        assert grant.json()["referral_awarded"]["referrer_id"] == admin["id"]
        assert grant.json()["referral_awarded"]["tokens_awarded"] == 50.0
