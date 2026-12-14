"""Referral & invite links with token-credit rewards (default 25% to referrer)."""

import re
import secrets
import uuid
from datetime import datetime
from typing import Any

from loguru import logger
from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text, select
from sqlalchemy.orm import Mapped, mapped_column

from src.auth.permissions import parse_allowed_tabs, serialize_allowed_tabs
from src.auth.service import UserNotFoundError, UserRecord, display_username
from src.core.db import Base, Database
from src.credits.service import CreditTransactionRecord

DEFAULT_COMMISSION_PCT = 25
DEFAULT_SIGNUP_BONUS = 50.0
_CODE_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{2,39}$")


class ReferralError(ValueError):
    """Domain validation or conflict error in referral/invite management."""


class ReferralNotFoundError(LookupError):
    """Requested referral link does not exist."""


class ReferralLinkRecord(Base):
    __tablename__ = "referral_links"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    code: Mapped[str] = mapped_column(String(40), unique=True, index=True)
    label: Mapped[str] = mapped_column(String(120), default="")
    owner_user_id: Mapped[str | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), index=True, default=None
    )
    commission_pct: Mapped[int] = mapped_column(Integer, default=DEFAULT_COMMISSION_PCT)
    signup_bonus: Mapped[float] = mapped_column(Float, default=0.0)
    allowed_tabs_json: Mapped[str | None] = mapped_column(Text, default=None)
    max_uses: Mapped[int | None] = mapped_column(Integer, default=None)
    uses_count: Mapped[int] = mapped_column(Integer, default=0)
    total_earned: Mapped[float] = mapped_column(Float, default=0.0)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)


class ReferralEarningRecord(Base):
    __tablename__ = "referral_earnings"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    link_id: Mapped[str | None] = mapped_column(
        ForeignKey("referral_links.id", ondelete="SET NULL"), index=True, default=None
    )
    referrer_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    referred_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    base_amount: Mapped[float] = mapped_column(Float)
    commission_pct: Mapped[int] = mapped_column(Integer, default=DEFAULT_COMMISSION_PCT)
    tokens_awarded: Mapped[float] = mapped_column(Float)
    reason: Mapped[str] = mapped_column(String(200), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now, index=True)


def normalize_ref_code(raw: str) -> str:
    cleaned = raw.strip().lower()
    if not _CODE_RE.match(cleaned):
        raise ReferralError("Код ссылки должен содержать 3–40 символов: латиница, цифры, - или _")
    return cleaned


class ReferralService:
    """Manages personal referral links, admin invite links, and 25% token commission accruals."""

    def __init__(self, db: Database) -> None:
        self._db = db

    def _session(self):
        return self._db.session()

    async def _generate_unique_code(self, session) -> str:
        for _ in range(12):
            candidate = secrets.token_hex(4)
            exists = await session.scalar(select(ReferralLinkRecord.id).where(ReferralLinkRecord.code == candidate))
            if exists is None:
                return candidate
        return uuid.uuid4().hex[:10]

    def _serialize_link(
        self,
        link: ReferralLinkRecord,
        users_by_id: dict[str, UserRecord],
    ) -> dict[str, Any]:
        owner = users_by_id.get(link.owner_user_id) if link.owner_user_id else None
        return {
            "id": link.id,
            "code": link.code,
            "label": link.label or "",
            "owner_user_id": link.owner_user_id,
            "owner_username": display_username(owner) if owner else None,
            "owner_email": owner.email if owner else None,
            "commission_pct": int(link.commission_pct if link.commission_pct is not None else DEFAULT_COMMISSION_PCT),
            "signup_bonus": round(float(link.signup_bonus or 0.0), 2),
            "allowed_tabs": parse_allowed_tabs(link.allowed_tabs_json),
            "max_uses": link.max_uses,
            "uses_count": int(link.uses_count or 0),
            "total_earned": round(float(link.total_earned or 0.0), 2),
            "enabled": bool(link.enabled),
            "created_at": link.created_at,
        }

    def _serialize_earning(
        self,
        rec: ReferralEarningRecord,
        users_by_id: dict[str, UserRecord],
    ) -> dict[str, Any]:
        referrer = users_by_id.get(rec.referrer_id)
        referred = users_by_id.get(rec.referred_id)
        return {
            "id": rec.id,
            "link_id": rec.link_id,
            "referrer_id": rec.referrer_id,
            "referrer_username": display_username(referrer) if referrer else rec.referrer_id,
            "referred_id": rec.referred_id,
            "referred_username": display_username(referred) if referred else rec.referred_id,
            "base_amount": round(float(rec.base_amount or 0.0), 2),
            "commission_pct": int(rec.commission_pct or 0),
            "tokens_awarded": round(float(rec.tokens_awarded or 0.0), 2),
            "reason": rec.reason or "",
            "created_at": rec.created_at,
        }

    async def get_or_create_personal_link(self, user_id: str) -> ReferralLinkRecord:
        async with self._session() as session:
            user = await session.get(UserRecord, user_id)
            if user is None:
                raise UserNotFoundError(user_id)
            link = await session.scalar(
                select(ReferralLinkRecord)
                .where(ReferralLinkRecord.owner_user_id == user_id)
                .order_by(ReferralLinkRecord.created_at.asc())
            )
            if link is not None:
                return link
            code = await self._generate_unique_code(session)
            link = ReferralLinkRecord(
                id=uuid.uuid4().hex[:16],
                code=code,
                label=f"Личная (@{display_username(user)})",
                owner_user_id=user_id,
                commission_pct=DEFAULT_COMMISSION_PCT,
                signup_bonus=DEFAULT_SIGNUP_BONUS,
                allowed_tabs_json=None,
                max_uses=None,
                uses_count=0,
                total_earned=0.0,
                enabled=True,
                created_at=datetime.now(),
            )
            session.add(link)
            await session.commit()
            return link

    async def get_my_summary(self, user_id: str) -> dict[str, Any]:
        link = await self.get_or_create_personal_link(user_id)
        async with self._session() as session:
            user = await session.get(UserRecord, user_id)
            if user is None:
                raise UserNotFoundError(user_id)
            owned_links = list(
                await session.scalars(
                    select(ReferralLinkRecord).where(ReferralLinkRecord.owner_user_id == user_id)
                )
            )
            invited_count = sum(int(item.uses_count or 0) for item in owned_links)
            earnings_rows = list(
                await session.scalars(
                    select(ReferralEarningRecord)
                    .where(ReferralEarningRecord.referrer_id == user_id)
                    .order_by(ReferralEarningRecord.created_at.desc())
                    .limit(25)
                )
            )
            total_earned = round(
                sum(float(item.total_earned or 0.0) for item in owned_links),
                2,
            )
            user_ids = {user_id, *(e.referred_id for e in earnings_rows)}
            users = list(await session.scalars(select(UserRecord).where(UserRecord.id.in_(user_ids))))
            users_by_id = {u.id: u for u in users}
            return {
                "code": link.code,
                "commission_pct": int(link.commission_pct if link.commission_pct is not None else DEFAULT_COMMISSION_PCT),
                "signup_bonus": round(float(link.signup_bonus or 0.0), 2),
                "enabled": bool(link.enabled),
                "invited_count": invited_count,
                "total_earned": total_earned,
                "credits_balance": round(float(user.credits_balance or 0.0), 2),
                "earnings": [self._serialize_earning(e, users_by_id) for e in earnings_rows],
            }

    async def apply_ref_on_signup(
        self,
        user_id: str,
        raw_code: str | None,
        *,
        only_if_recent: bool = False,
    ) -> bool:
        """Attach a newly registered user to a referral/invite link. Never raises on invalid/expired codes."""
        if not raw_code or not raw_code.strip():
            return False
        code = raw_code.strip().lower()
        if not _CODE_RE.match(code):
            return False

        now = datetime.now()
        async with self._session() as session:
            user = await session.get(UserRecord, user_id)
            if user is None or user.referred_by_link_id is not None:
                return False
            if only_if_recent and (now - user.created_at).total_seconds() > 180:
                return False

            link = await session.scalar(select(ReferralLinkRecord).where(ReferralLinkRecord.code == code))
            if link is None or not link.enabled:
                return False
            if link.owner_user_id and link.owner_user_id == user.id:
                return False
            if link.max_uses is not None and int(link.uses_count or 0) >= link.max_uses:
                return False

            user.referred_by_link_id = link.id
            user.referred_by_user_id = link.owner_user_id
            link.uses_count = int(link.uses_count or 0) + 1

            bonus = round(float(link.signup_bonus or 0.0), 2)
            if bonus > 0:
                new_balance = round(float(user.credits_balance or 0.0) + bonus, 2)
                user.credits_balance = new_balance
                session.add(
                    CreditTransactionRecord(
                        id=uuid.uuid4().hex[:16],
                        user_id=user.id,
                        amount=bonus,
                        balance_after=new_balance,
                        kind="signup_bonus",
                        ref_id=f"signup_bonus:{user.id}",
                        reason=f"Бонус по ссылке {link.code}",
                        created_at=now,
                    )
                )

            if link.allowed_tabs_json is not None and user.role != "admin":
                user.allowed_tabs_json = link.allowed_tabs_json

            user.updated_at = now
            await session.commit()
            logger.info(
                f"[referrals] applied ref={link.code} to user={user.id} "
                f"(referrer={link.owner_user_id}, bonus={bonus})"
            )
            return True

    async def credit_user(
        self,
        user_id: str,
        amount: float,
        reason: str = "",
        *,
        trigger_referral: bool = True,
    ) -> dict[str, Any]:
        """Adjust a user's token balance and optionally award referrer commission (default 25%) in tokens."""
        delta = round(float(amount), 2)
        if delta == 0:
            raise ReferralError("Сумма начисления должна отличаться от нуля")
        clean_reason = reason.strip()[:200]
        now = datetime.now()

        async with self._session() as session:
            user_stmt = select(UserRecord).where(UserRecord.id == user_id)
            if self._db.is_postgres:
                user_stmt = user_stmt.with_for_update()
            user = await session.scalar(user_stmt)
            if user is None:
                raise UserNotFoundError(user_id)

            old_balance = round(float(user.credits_balance or 0.0), 2)
            new_balance = round(max(0.0, old_balance + delta), 2)
            actual_delta = round(new_balance - old_balance, 2)
            user.credits_balance = new_balance
            user.updated_at = now
            if actual_delta != 0:
                session.add(
                    CreditTransactionRecord(
                        id=uuid.uuid4().hex[:16],
                        user_id=user.id,
                        amount=actual_delta,
                        balance_after=new_balance,
                        kind="topup" if (delta > 0 and trigger_referral) else "admin_adjust",
                        ref_id=None,
                        reason=clean_reason or ("Пополнение баланса" if delta > 0 else "Корректировка баланса"),
                        created_at=now,
                    )
                )

            awarded_info: dict[str, Any] | None = None
            if delta > 0 and trigger_referral and user.referred_by_user_id and user.referred_by_user_id != user.id:
                ref_stmt = select(UserRecord).where(UserRecord.id == user.referred_by_user_id)
                if self._db.is_postgres:
                    ref_stmt = ref_stmt.with_for_update()
                referrer = await session.scalar(ref_stmt)
                if referrer is not None:
                    link = (
                        await session.get(ReferralLinkRecord, user.referred_by_link_id)
                        if user.referred_by_link_id
                        else None
                    )
                    pct = (
                        int(link.commission_pct)
                        if link is not None and link.commission_pct is not None
                        else DEFAULT_COMMISSION_PCT
                    )
                    if pct > 0:
                        tokens = round(delta * pct / 100.0, 2)
                        if tokens > 0:
                            ref_balance = round(float(referrer.credits_balance or 0.0) + tokens, 2)
                            referrer.credits_balance = ref_balance
                            referrer.updated_at = now
                            if link is not None:
                                link.total_earned = round(float(link.total_earned or 0.0) + tokens, 2)
                            earning_id = uuid.uuid4().hex[:16]
                            session.add(
                                ReferralEarningRecord(
                                    id=earning_id,
                                    link_id=link.id if link else None,
                                    referrer_id=referrer.id,
                                    referred_id=user.id,
                                    base_amount=delta,
                                    commission_pct=pct,
                                    tokens_awarded=tokens,
                                    reason=clean_reason or "Пополнение баланса",
                                    created_at=now,
                                )
                            )
                            session.add(
                                CreditTransactionRecord(
                                    id=uuid.uuid4().hex[:16],
                                    user_id=referrer.id,
                                    amount=tokens,
                                    balance_after=ref_balance,
                                    kind="referral",
                                    ref_id=f"ref_earn:{earning_id}",
                                    reason=f"Реферал @{display_username(user)} ({pct}%)",
                                    created_at=now,
                                )
                            )
                            awarded_info = {
                                "referrer_id": referrer.id,
                                "referrer_username": display_username(referrer),
                                "tokens_awarded": tokens,
                                "commission_pct": pct,
                            }

            await session.commit()
            return {
                "user_id": user.id,
                "credits_balance": new_balance,
                "referral_awarded": awarded_info,
            }

    async def admin_overview(self) -> dict[str, Any]:
        async with self._session() as session:
            links = list(
                await session.scalars(select(ReferralLinkRecord).order_by(ReferralLinkRecord.created_at.desc()))
            )
            earnings = list(
                await session.scalars(
                    select(ReferralEarningRecord).order_by(ReferralEarningRecord.created_at.desc()).limit(50)
                )
            )
            user_ids = {
                *(l.owner_user_id for l in links if l.owner_user_id),
                *(e.referrer_id for e in earnings),
                *(e.referred_id for e in earnings),
            }
            users = (
                list(await session.scalars(select(UserRecord).where(UserRecord.id.in_(user_ids))))
                if user_ids
                else []
            )
            users_by_id = {u.id: u for u in users}

            total_invited = sum(int(l.uses_count or 0) for l in links)
            total_tokens_awarded = round(sum(float(l.total_earned or 0.0) for l in links), 2)
            active_links = sum(1 for l in links if l.enabled)

            return {
                "stats": {
                    "total_links": len(links),
                    "active_links": active_links,
                    "total_invited": total_invited,
                    "total_tokens_awarded": total_tokens_awarded,
                    "default_commission_pct": DEFAULT_COMMISSION_PCT,
                },
                "links": [self._serialize_link(l, users_by_id) for l in links],
                "earnings": [self._serialize_earning(e, users_by_id) for e in earnings],
            }

    async def create_link(
        self,
        *,
        label: str,
        code: str | None = None,
        owner_user_id: str | None = None,
        commission_pct: int = DEFAULT_COMMISSION_PCT,
        signup_bonus: float = 0.0,
        allowed_tabs: list[str] | None = None,
        max_uses: int | None = None,
        enabled: bool = True,
    ) -> dict[str, Any]:
        if commission_pct < 0 or commission_pct > 100:
            raise ReferralError("Процент комиссии должен быть от 0 до 100")
        if signup_bonus < 0 or signup_bonus > 1_000_000:
            raise ReferralError("Бонус при регистрации не может быть отрицательным")
        if max_uses is not None and max_uses < 1:
            raise ReferralError("Лимит использований должен быть ≥ 1")

        async with self._session() as session:
            users_by_id: dict[str, UserRecord] = {}
            if owner_user_id:
                owner = await session.get(UserRecord, owner_user_id)
                if owner is None:
                    raise UserNotFoundError(owner_user_id)
                users_by_id[owner.id] = owner

            if code and code.strip():
                norm_code = normalize_ref_code(code)
                taken = await session.scalar(
                    select(ReferralLinkRecord.id).where(ReferralLinkRecord.code == norm_code)
                )
                if taken is not None:
                    raise ReferralError("Ссылка с таким кодом уже существует")
            else:
                norm_code = await self._generate_unique_code(session)

            link = ReferralLinkRecord(
                id=uuid.uuid4().hex[:16],
                code=norm_code,
                label=label.strip()[:120] or f"Ссылка {norm_code}",
                owner_user_id=owner_user_id or None,
                commission_pct=int(commission_pct),
                signup_bonus=round(float(signup_bonus), 2),
                allowed_tabs_json=serialize_allowed_tabs(allowed_tabs) if allowed_tabs is not None else None,
                max_uses=max_uses,
                uses_count=0,
                total_earned=0.0,
                enabled=bool(enabled),
                created_at=datetime.now(),
            )
            session.add(link)
            await session.commit()
            return self._serialize_link(link, users_by_id)

    async def update_link(
        self,
        link_id: str,
        *,
        label: str | None = None,
        owner_user_id: str | None = None,
        update_owner: bool = False,
        commission_pct: int | None = None,
        signup_bonus: float | None = None,
        allowed_tabs: list[str] | None = None,
        update_allowed_tabs: bool = False,
        max_uses: int | None = None,
        update_max_uses: bool = False,
        enabled: bool | None = None,
    ) -> dict[str, Any]:
        async with self._session() as session:
            link = await session.get(ReferralLinkRecord, link_id)
            if link is None:
                raise ReferralNotFoundError(link_id)

            if label is not None:
                link.label = label.strip()[:120] or link.label
            if update_owner:
                if owner_user_id:
                    owner = await session.get(UserRecord, owner_user_id)
                    if owner is None:
                        raise UserNotFoundError(owner_user_id)
                    link.owner_user_id = owner.id
                else:
                    link.owner_user_id = None
            if commission_pct is not None:
                if commission_pct < 0 or commission_pct > 100:
                    raise ReferralError("Процент комиссии должен быть от 0 до 100")
                link.commission_pct = int(commission_pct)
            if signup_bonus is not None:
                if signup_bonus < 0 or signup_bonus > 1_000_000:
                    raise ReferralError("Бонус при регистрации не может быть отрицательным")
                link.signup_bonus = round(float(signup_bonus), 2)
            if update_allowed_tabs:
                link.allowed_tabs_json = serialize_allowed_tabs(allowed_tabs) if allowed_tabs is not None else None
            if update_max_uses:
                if max_uses is not None and max_uses < 1:
                    raise ReferralError("Лимит использований должен быть ≥ 1")
                link.max_uses = max_uses
            if enabled is not None:
                link.enabled = bool(enabled)

            await session.commit()

            users_by_id: dict[str, UserRecord] = {}
            if link.owner_user_id:
                owner = await session.get(UserRecord, link.owner_user_id)
                if owner is not None:
                    users_by_id[owner.id] = owner
            return self._serialize_link(link, users_by_id)

    async def delete_link(self, link_id: str) -> None:
        async with self._session() as session:
            link = await session.get(ReferralLinkRecord, link_id)
            if link is None:
                raise ReferralNotFoundError(link_id)
            await session.delete(link)
            await session.commit()
