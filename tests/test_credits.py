import re
from pathlib import Path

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
        api_token="svc-secret-token",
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


def test_credits_ledger_charge_refund_and_referral(tmp_path: Path):
    mailer, outbox = _mailer()
    app = create_app(_settings(tmp_path), mailer=mailer)
    svc_headers = {"Authorization": "Bearer svc-secret-token"}

    with TestClient(app) as admin_c, TestClient(app) as alice_c, TestClient(app) as bob_c, TestClient(app) as svc_c:
        admin_user = _register_and_verify(
            admin_c, outbox, username="boss", email="boss@example.com", password="password123"
        )
        assert admin_user["role"] == "admin"

        alice = _register_and_verify(
            alice_c, outbox, username="alice", email="alice@example.com", password="password123"
        )
        ref_code = alice_c.get("/api/auth/referral").json()["code"]

        # Bob signs up via Alice's link (+50 signup_bonus in ledger)
        bob = _register_and_verify(
            bob_c,
            outbox,
            username="bob",
            email="bob@example.com",
            password="password123",
            ref_code=ref_code,
        )
        assert bob["credits_balance"] == 50.0

        # Bob checks /api/credits/me
        me = bob_c.get("/api/credits/me")
        assert me.status_code == 200, me.text
        me_data = me.json()
        assert me_data["credits_balance"] == 50.0
        assert me_data["rate_per_minute"] == 1.0
        assert [(p["credits"], p["price_usd"]) for p in me_data["packages"]] == [
            (10, 5),
            (100, 50),
            (200, 100),
        ]
        assert len(me_data["transactions"]) == 1
        assert me_data["transactions"][0]["kind"] == "signup_bonus"
        assert me_data["transactions"][0]["amount"] == 50.0

        # Admin grants Bob 40 -> Bob has 90, Alice gets +10 referral commission in ledger
        grant = admin_c.post(
            f"/api/admin/users/{bob['id']}/credits",
            json={"amount": 40, "reason": "Пополнение", "trigger_referral": True},
        )
        assert grant.status_code == 200, grant.text
        assert grant.json()["credits_balance"] == 90.0

        alice_me = alice_c.get("/api/credits/me").json()
        assert alice_me["credits_balance"] == 10.0
        assert alice_me["transactions"][0]["kind"] == "referral"
        assert alice_me["transactions"][0]["amount"] == 10.0

        # Non-admin user cannot call /api/credits/charge or /refund
        forbidden = bob_c.post(
            "/api/credits/charge",
            json={"user_id": bob["id"], "amount": 5, "ref_id": "reel:x1"},
        )
        assert forbidden.status_code == 403

        # Service charges Bob 12.5 credits for reel:r1
        ch1 = svc_c.post(
            "/api/credits/charge",
            headers=svc_headers,
            json={"user_id": bob["id"], "amount": 12.5, "ref_id": "reel:r1", "reason": "Ролик Test"},
        )
        assert ch1.status_code == 200, ch1.text
        ch1_data = ch1.json()
        assert ch1_data["charged"] == 12.5
        assert ch1_data["credits_balance"] == 77.5
        assert ch1_data["deduplicated"] is False

        # Repeat charge with same ref_id is idempotent
        ch2 = svc_c.post(
            "/api/credits/charge",
            headers=svc_headers,
            json={"user_id": bob["id"], "amount": 12.5, "ref_id": "reel:r1", "reason": "Ролик Test"},
        )
        assert ch2.status_code == 200
        assert ch2.json()["deduplicated"] is True
        assert ch2.json()["credits_balance"] == 77.5

        # Over-budget charge -> 402 insufficient_credits, balance untouched
        fail_402 = svc_c.post(
            "/api/credits/charge",
            headers=svc_headers,
            json={"user_id": bob["id"], "amount": 100.0, "ref_id": "reel:r2"},
        )
        assert fail_402.status_code == 402
        err = fail_402.json()
        assert err["code"] == "insufficient_credits"
        assert err["required"] == 100.0
        assert err["available"] == 77.5
        assert bob_c.get("/api/credits/me").json()["credits_balance"] == 77.5

        # Refund reel:r1 restores 12.5 -> 90.0; second refund is idempotent
        rf1 = svc_c.post(
            "/api/credits/refund",
            headers=svc_headers,
            json={"ref_id": "reel:r1", "reason": "Ошибка видео"},
        )
        assert rf1.status_code == 200, rf1.text
        assert rf1.json()["refunded"] is True
        assert rf1.json()["already_refunded"] is False
        assert rf1.json()["credits_balance"] == 90.0

        rf2 = svc_c.post(
            "/api/credits/refund",
            headers=svc_headers,
            json={"ref_id": "reel:r1", "reason": "Ошибка видео"},
        )
        assert rf2.status_code == 200
        assert rf2.json()["refunded"] is False
        assert rf2.json()["already_refunded"] is True
        assert bob_c.get("/api/credits/me").json()["credits_balance"] == 90.0

        # Unknown ref_id refund is clean no-op
        rf_unknown = svc_c.post(
            "/api/credits/refund",
            headers=svc_headers,
            json={"ref_id": "reel:nonexistent"},
        )
        assert rf_unknown.status_code == 200
        assert rf_unknown.json()["refunded"] is False
        assert rf_unknown.json()["already_refunded"] is False

        # Admin overview aggregates
        ov = admin_c.get("/api/admin/credits")
        assert ov.status_code == 200, ov.text
        ov_data = ov.json()
        assert ov_data["stats"]["total_balances"] == 100.0  # Bob 90 + Alice 10
        assert ov_data["stats"]["total_topups"] == 100.0  # 50 bonus + 40 topup + 10 referral
        assert ov_data["stats"]["total_charged"] == 12.5
        assert ov_data["stats"]["total_refunded"] == 12.5
        assert len(ov_data["transactions"]) == 5
