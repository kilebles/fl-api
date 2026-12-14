"""Transactional credit ledger, package pricing, charging, and idempotent refunds."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import DateTime, Float, ForeignKey, String, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Mapped, mapped_column

from src.auth.service import UserNotFoundError, UserRecord, display_username
from src.core.db import Base, Database

CREDITS_PER_MINUTE = 1.0

CREDIT_PACKAGES: tuple[dict[str, Any], ...] = (
    {"id": "pack_10", "credits": 10, "price_usd": 5},
    {"id": "pack_100", "credits": 100, "price_usd": 50},
    {"id": "pack_200", "credits": 200, "price_usd": 100},
)


def _fmt_credits(val: float) -> str:
    return f"{round(float(val), 2):.2f}".rstrip("0").rstrip(".")


class CreditsError(ValueError):
    """Domain validation error in credits operations."""


class InsufficientCreditsError(CreditsError):
    """Raised when a user does not have enough credits to launch a billable task."""

    def __init__(self, required: float, available: float) -> None:
        self.required = round(float(required), 2)
        self.available = round(float(available), 2)
        super().__init__(
            f"Недостаточно кредитов: нужно {_fmt_credits(self.required)} кр., "
            f"на балансе {_fmt_credits(self.available)} кр."
        )


class CreditTransactionRecord(Base):
    __tablename__ = "credit_transactions"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    amount: Mapped[float] = mapped_column(Float)
    balance_after: Mapped[float] = mapped_column(Float)
    kind: Mapped[str] = mapped_column(String(24), index=True)
    ref_id: Mapped[str | None] = mapped_column(String(120), unique=True, index=True, default=None)
    reason: Mapped[str] = mapped_column(String(240), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now, index=True)


class CreditsService:
    """Manages atomic balance charges, idempotent refunds, pricing, and transaction history."""

    def __init__(self, db: Database) -> None:
        self._db = db

    def _session(self):
        return self._db.session()

    async def _get_user_for_update(self, session, user_id: str) -> UserRecord | None:
        stmt = select(UserRecord).where(UserRecord.id == user_id)
        if self._db.is_postgres:
            stmt = stmt.with_for_update()
        return await session.scalar(stmt)

    @staticmethod
    def _serialize_tx(tx: CreditTransactionRecord, username: str | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": tx.id,
            "user_id": tx.user_id,
            "amount": round(float(tx.amount), 2),
            "balance_after": round(float(tx.balance_after), 2),
            "kind": tx.kind,
            "ref_id": tx.ref_id,
            "reason": tx.reason or "",
            "created_at": tx.created_at,
        }
        if username is not None:
            out["username"] = username
        return out

    async def charge(
        self,
        *,
        user_id: str,
        amount: float,
        ref_id: str,
        reason: str = "",
    ) -> dict[str, Any]:
        cost = round(float(amount), 2)
        clean_ref = ref_id.strip()[:120]
        if cost <= 0:
            raise CreditsError("Сумма списания должна быть положительной")
        if not clean_ref:
            raise CreditsError("Требуется ref_id для списания")
        clean_reason = reason.strip()[:240] or "Списание за видео"
        now = datetime.now()

        async with self._session() as session:
            existing = await session.scalar(
                select(CreditTransactionRecord).where(CreditTransactionRecord.ref_id == clean_ref)
            )
            if existing is not None:
                user = await session.get(UserRecord, existing.user_id)
                cur_balance = round(float(user.credits_balance or 0.0), 2) if user else round(float(existing.balance_after), 2)
                return {
                    "id": existing.id,
                    "user_id": existing.user_id,
                    "amount": round(float(existing.amount), 2),
                    "charged": round(abs(float(existing.amount)), 2),
                    "balance_after": round(float(existing.balance_after), 2),
                    "credits_balance": cur_balance,
                    "ref_id": existing.ref_id,
                    "deduplicated": True,
                }

            user = await self._get_user_for_update(session, user_id)
            if user is None:
                raise UserNotFoundError(user_id)

            balance = round(float(user.credits_balance or 0.0), 2)
            if balance + 1e-9 < cost:
                raise InsufficientCreditsError(cost, balance)

            new_balance = round(max(0.0, balance - cost), 2)
            user.credits_balance = new_balance
            user.updated_at = now
            tx = CreditTransactionRecord(
                id=uuid.uuid4().hex[:16],
                user_id=user.id,
                amount=-cost,
                balance_after=new_balance,
                kind="charge",
                ref_id=clean_ref,
                reason=clean_reason,
                created_at=now,
            )
            session.add(tx)
            try:
                await session.commit()
            except IntegrityError:
                await session.rollback()
                existing = await session.scalar(
                    select(CreditTransactionRecord).where(CreditTransactionRecord.ref_id == clean_ref)
                )
                if existing is not None:
                    cur_user = await session.get(UserRecord, existing.user_id)
                    cur_balance = (
                        round(float(cur_user.credits_balance or 0.0), 2)
                        if cur_user
                        else round(float(existing.balance_after), 2)
                    )
                    return {
                        "id": existing.id,
                        "user_id": existing.user_id,
                        "amount": round(float(existing.amount), 2),
                        "charged": round(abs(float(existing.amount)), 2),
                        "balance_after": round(float(existing.balance_after), 2),
                        "credits_balance": cur_balance,
                        "ref_id": existing.ref_id,
                        "deduplicated": True,
                    }
                raise

            return {
                "id": tx.id,
                "user_id": user.id,
                "amount": -cost,
                "charged": cost,
                "balance_after": new_balance,
                "credits_balance": new_balance,
                "ref_id": clean_ref,
                "deduplicated": False,
            }

    async def refund(self, *, ref_id: str, reason: str = "") -> dict[str, Any]:
        orig_ref = ref_id.strip()[:100]
        if not orig_ref:
            raise CreditsError("Требуется ref_id для возврата")
        refund_ref = f"refund:{orig_ref}"
        now = datetime.now()

        async with self._session() as session:
            existing_refund = await session.scalar(
                select(CreditTransactionRecord).where(CreditTransactionRecord.ref_id == refund_ref)
            )
            if existing_refund is not None:
                return {
                    "refunded": False,
                    "already_refunded": True,
                    "amount": round(float(existing_refund.amount), 2),
                    "user_id": existing_refund.user_id,
                    "credits_balance": round(float(existing_refund.balance_after), 2),
                }

            orig = await session.scalar(
                select(CreditTransactionRecord).where(
                    CreditTransactionRecord.ref_id == orig_ref,
                    CreditTransactionRecord.kind == "charge",
                )
            )
            if orig is None:
                return {
                    "refunded": False,
                    "already_refunded": False,
                    "amount": 0.0,
                    "user_id": None,
                    "credits_balance": None,
                }

            user = await self._get_user_for_update(session, orig.user_id)
            if user is None:
                return {
                    "refunded": False,
                    "already_refunded": False,
                    "amount": 0.0,
                    "user_id": None,
                    "credits_balance": None,
                }

            refund_amount = round(abs(float(orig.amount)), 2)
            new_balance = round(float(user.credits_balance or 0.0) + refund_amount, 2)
            user.credits_balance = new_balance
            user.updated_at = now

            clean_reason = reason.strip()[:240] or f"Возврат: {orig.reason}"[:240]
            tx = CreditTransactionRecord(
                id=uuid.uuid4().hex[:16],
                user_id=user.id,
                amount=refund_amount,
                balance_after=new_balance,
                kind="refund",
                ref_id=refund_ref,
                reason=clean_reason,
                created_at=now,
            )
            session.add(tx)
            try:
                await session.commit()
            except IntegrityError:
                await session.rollback()
                existing_refund = await session.scalar(
                    select(CreditTransactionRecord).where(CreditTransactionRecord.ref_id == refund_ref)
                )
                if existing_refund is not None:
                    return {
                        "refunded": False,
                        "already_refunded": True,
                        "amount": round(float(existing_refund.amount), 2),
                        "user_id": existing_refund.user_id,
                        "credits_balance": round(float(existing_refund.balance_after), 2),
                    }
                raise

            return {
                "refunded": True,
                "already_refunded": False,
                "amount": refund_amount,
                "user_id": user.id,
                "credits_balance": new_balance,
            }

    async def get_user_summary(self, user_id: str, limit: int = 50) -> dict[str, Any]:
        async with self._session() as session:
            user = await session.get(UserRecord, user_id)
            if user is None:
                raise UserNotFoundError(user_id)
            rows = list(
                await session.scalars(
                    select(CreditTransactionRecord)
                    .where(CreditTransactionRecord.user_id == user_id)
                    .order_by(CreditTransactionRecord.created_at.desc())
                    .limit(limit)
                )
            )
            return {
                "credits_balance": round(float(user.credits_balance or 0.0), 2),
                "rate_per_minute": CREDITS_PER_MINUTE,
                "packages": list(CREDIT_PACKAGES),
                "transactions": [self._serialize_tx(tx) for tx in rows],
            }

    async def admin_overview(self, limit: int = 100) -> dict[str, Any]:
        async with self._session() as session:
            total_balances = round(
                float(await session.scalar(select(func.coalesce(func.sum(UserRecord.credits_balance), 0.0))) or 0.0),
                2,
            )
            total_charged = round(
                float(
                    await session.scalar(
                        select(func.coalesce(func.sum(func.abs(CreditTransactionRecord.amount)), 0.0)).where(
                            CreditTransactionRecord.kind == "charge"
                        )
                    )
                    or 0.0
                ),
                2,
            )
            total_refunded = round(
                float(
                    await session.scalar(
                        select(func.coalesce(func.sum(CreditTransactionRecord.amount), 0.0)).where(
                            CreditTransactionRecord.kind == "refund"
                        )
                    )
                    or 0.0
                ),
                2,
            )
            total_topups = round(
                float(
                    await session.scalar(
                        select(func.coalesce(func.sum(CreditTransactionRecord.amount), 0.0)).where(
                            CreditTransactionRecord.kind.in_(("topup", "signup_bonus", "referral", "admin_adjust")),
                            CreditTransactionRecord.amount > 0,
                        )
                    )
                    or 0.0
                ),
                2,
            )
            rows = list(
                await session.scalars(
                    select(CreditTransactionRecord)
                    .order_by(CreditTransactionRecord.created_at.desc())
                    .limit(limit)
                )
            )
            user_ids = {r.user_id for r in rows}
            users = (
                list(await session.scalars(select(UserRecord).where(UserRecord.id.in_(user_ids))))
                if user_ids
                else []
            )
            users_by_id = {u.id: u for u in users}
            return {
                "stats": {
                    "total_balances": total_balances,
                    "total_topups": total_topups,
                    "total_charged": total_charged,
                    "total_refunded": total_refunded,
                    "rate_per_minute": CREDITS_PER_MINUTE,
                },
                "transactions": [
                    self._serialize_tx(
                        tx,
                        username=display_username(users_by_id[tx.user_id])
                        if tx.user_id in users_by_id
                        else tx.user_id,
                    )
                    for tx in rows
                ],
            }
