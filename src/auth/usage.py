"""Per-user tab quota enforcement and cross-module activity metering."""

from __future__ import annotations

import asyncio
import time
from datetime import UTC, datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from loguru import logger
from sqlalchemy import DateTime, ForeignKey, Integer, String, delete, func, select
from sqlalchemy.orm import Mapped, mapped_column

from src.auth.permissions import (
    APP_TABS,
    TAB_BY_ID,
    TAB_ORDER,
    TabAccessDeniedError,
    TabLimitExceededError,
    check_tab_access,
    classify_request,
    parse_allowed_tabs,
    parse_tab_limits,
)
from src.core.db import Base, Database
from src.core.time import utcnow

if TYPE_CHECKING:
    from src.auth.service import UserRecord

try:
    _MOSCOW_TZ = ZoneInfo("Europe/Moscow")
except ZoneInfoNotFoundError:
    _MOSCOW_TZ = timezone(timedelta(hours=3))

_FLUSH_INTERVAL_SEC = 15.0
_FLUSH_MAX_KEYS = 64
_RETENTION_DAYS = 90


class UserDailyUsageRecord(Base):
    __tablename__ = "user_daily_usage"

    day: Mapped[str] = mapped_column(String(10), primary_key=True)
    user_id: Mapped[str] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"),
        primary_key=True,
        index=True,
    )
    tab: Mapped[str] = mapped_column(String(32), primary_key=True)
    launches: Mapped[int] = mapped_column(Integer, default=0)
    mutations: Mapped[int] = mapped_column(Integer, default=0)
    requests: Mapped[int] = mapped_column(Integer, default=0)
    limit_hits: Mapped[int] = mapped_column(Integer, default=0)
    last_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class UserActivityEventRecord(Base):
    __tablename__ = "user_activity_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    tab: Mapped[str] = mapped_column(String(32), index=True)
    kind: Mapped[str] = mapped_column(String(16))
    action: Mapped[str] = mapped_column(String(80))
    method: Mapped[str] = mapped_column(String(8))
    path: Mapped[str] = mapped_column(String(255))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)


def moscow_day_str(now_utc: datetime | None = None) -> str:
    """Return `YYYY-MM-DD` date key in `Europe/Moscow`."""
    base = (now_utc or utcnow()).replace(tzinfo=UTC)
    return base.astimezone(_MOSCOW_TZ).strftime("%Y-%m-%d")


def _day_range(days: int) -> list[str]:
    clamped = max(1, min(90, int(days)))
    today_msk = utcnow().replace(tzinfo=UTC).astimezone(_MOSCOW_TZ).date()
    return [(today_msk - timedelta(days=offset)).isoformat() for offset in range(clamped - 1, -1, -1)]


def _window_start_utc(first_day: str) -> datetime:
    d = datetime.strptime(first_day, "%Y-%m-%d").date()
    start_msk = datetime(d.year, d.month, d.day, tzinfo=_MOSCOW_TZ)
    return start_msk.astimezone(UTC).replace(tzinfo=None)


class UsageTracker:
    """Tracks per-user requests/actions across tabs and enforces tab ACL + daily launch limits."""

    def __init__(self, db: Database) -> None:
        self._session = db.session
        self._read_buf: dict[tuple[str, str, str], tuple[int, datetime]] = {}
        self._last_flush = time.monotonic()
        self._write_lock = asyncio.Lock()
        self._writes_since_prune = 0

    async def check_and_record(self, user: UserRecord, method: str, raw_uri: str) -> None:
        """Enforce tab access + daily launch limit for `user` and record usage."""
        policy = classify_request(method, raw_uri)
        allowed, reason = check_tab_access(user, policy)
        if not allowed:
            raise TabAccessDeniedError(reason or "Нет доступа к разделу")

        if policy.kind == "ignore" or not policy.tab:
            return

        now = utcnow()
        day = moscow_day_str(now)
        tab = policy.tab

        if policy.kind == "read":
            await self._record_read(day, user.id, tab, now)
            return

        path = (urlparse(raw_uri or "/").path or "/")[:255]
        upper_method = (method or "POST").upper()[:8]
        label = TAB_BY_ID[tab].label if tab in TAB_BY_ID else tab

        if policy.kind == "launch" and user.role != "admin":
            limit = parse_tab_limits(user.tab_limits_json).get(tab, 0)
            if limit > 0:
                async with self._write_lock:
                    used_today = await self._launches_for_day(day, user.id, tab)
                    if used_today >= limit:
                        try:
                            await self._write_action_locked(
                                day=day,
                                user_id=user.id,
                                tab=tab,
                                kind="limit_hit",
                                action=f"Лимит ({used_today}/{limit}): {policy.action or label}",
                                method=upper_method,
                                path=path,
                                now=now,
                            )
                        except Exception as e:
                            logger.warning(f"[usage] failed writing limit_hit event: {e}")
                        raise TabLimitExceededError(
                            f"Достигнут дневной лимит по разделу «{label}» ({used_today}/{limit})"
                        )

        try:
            async with self._write_lock:
                await self._write_action_locked(
                    day=day,
                    user_id=user.id,
                    tab=tab,
                    kind=policy.kind,
                    action=policy.action or label,
                    method=upper_method,
                    path=path,
                    now=now,
                )
        except Exception as e:
            logger.warning(f"[usage] failed recording action {policy.kind} for {user.id}: {e}")

    async def _record_read(self, day: str, user_id: str, tab: str, now: datetime) -> None:
        key = (day, user_id, tab)
        prev_count, _ = self._read_buf.get(key, (0, now))
        self._read_buf[key] = (prev_count + 1, now)
        if len(self._read_buf) >= _FLUSH_MAX_KEYS or (time.monotonic() - self._last_flush) >= _FLUSH_INTERVAL_SEC:
            await self.flush()

    async def flush(self) -> None:
        """Persist buffered read-request counts into `user_daily_usage`."""
        if not self._read_buf:
            return
        async with self._write_lock:
            if not self._read_buf:
                return
            pending = self._read_buf
            self._read_buf = {}
            self._last_flush = time.monotonic()
            try:
                async with self._session() as session:
                    for (day, user_id, tab), (count, last_at) in pending.items():
                        row = await session.get(UserDailyUsageRecord, (day, user_id, tab))
                        if row is None:
                            row = UserDailyUsageRecord(
                                day=day,
                                user_id=user_id,
                                tab=tab,
                                launches=0,
                                mutations=0,
                                requests=count,
                                limit_hits=0,
                                last_at=last_at,
                            )
                            session.add(row)
                        else:
                            row.requests += count
                            if last_at > row.last_at:
                                row.last_at = last_at
                    await session.commit()
            except Exception as e:
                logger.warning(f"[usage] failed flushing read buffer: {e}")
                for key, (count, ts) in pending.items():
                    prev_count, prev_ts = self._read_buf.get(key, (0, ts))
                    self._read_buf[key] = (prev_count + count, max(prev_ts, ts))

    async def _launches_for_day(self, day: str, user_id: str, tab: str) -> int:
        async with self._session() as session:
            val = await session.scalar(
                select(UserDailyUsageRecord.launches).where(
                    UserDailyUsageRecord.day == day,
                    UserDailyUsageRecord.user_id == user_id,
                    UserDailyUsageRecord.tab == tab,
                )
            )
            return int(val or 0)

    async def _write_action_locked(
        self,
        *,
        day: str,
        user_id: str,
        tab: str,
        kind: str,
        action: str,
        method: str,
        path: str,
        now: datetime,
    ) -> None:
        async with self._session() as session:
            row = await session.get(UserDailyUsageRecord, (day, user_id, tab))
            if row is None:
                row = UserDailyUsageRecord(
                    day=day,
                    user_id=user_id,
                    tab=tab,
                    launches=1 if kind == "launch" else 0,
                    mutations=1 if kind == "mutation" else 0,
                    requests=1,
                    limit_hits=1 if kind == "limit_hit" else 0,
                    last_at=now,
                )
                session.add(row)
            else:
                if kind == "launch":
                    row.launches += 1
                elif kind == "mutation":
                    row.mutations += 1
                elif kind == "limit_hit":
                    row.limit_hits += 1
                row.requests += 1
                if now > row.last_at:
                    row.last_at = now

            session.add(
                UserActivityEventRecord(
                    user_id=user_id,
                    tab=tab,
                    kind=kind,
                    action=action[:80],
                    method=method,
                    path=path,
                    created_at=now,
                )
            )
            self._writes_since_prune += 1
            if self._writes_since_prune >= 200:
                self._writes_since_prune = 0
                cutoff_dt = now - timedelta(days=_RETENTION_DAYS)
                cutoff_day = moscow_day_str(cutoff_dt)
                await session.execute(
                    delete(UserActivityEventRecord).where(UserActivityEventRecord.created_at < cutoff_dt)
                )
                await session.execute(delete(UserDailyUsageRecord).where(UserDailyUsageRecord.day < cutoff_day))
            await session.commit()

    async def user_activity_summaries(self) -> dict[str, dict[str, Any]]:
        """Lightweight per-user stats (`last_active_at`, `launches_today`, `launches_7d`) for `/api/admin/users`."""
        await self.flush()
        days_7 = _day_range(7)
        today = days_7[-1]
        since_7 = days_7[0]

        async with self._session() as session:
            last_rows = (
                await session.execute(
                    select(UserDailyUsageRecord.user_id, func.max(UserDailyUsageRecord.last_at))
                    .group_by(UserDailyUsageRecord.user_id)
                )
            ).all()
            window_rows = (
                await session.execute(
                    select(
                        UserDailyUsageRecord.user_id,
                        UserDailyUsageRecord.day,
                        func.sum(UserDailyUsageRecord.launches),
                    )
                    .where(UserDailyUsageRecord.day >= since_7)
                    .group_by(UserDailyUsageRecord.user_id, UserDailyUsageRecord.day)
                )
            ).all()

        out: dict[str, dict[str, Any]] = {}
        for uid, last_at in last_rows:
            out.setdefault(uid, {"last_active_at": None, "launches_today": 0, "launches_7d": 0})[
                "last_active_at"
            ] = last_at
        for uid, day, total_launches in window_rows:
            entry = out.setdefault(uid, {"last_active_at": None, "launches_today": 0, "launches_7d": 0})
            n = int(total_launches or 0)
            entry["launches_7d"] += n
            if day == today:
                entry["launches_today"] += n
        return out

    async def admin_usage_report(
        self,
        *,
        days: int = 7,
        user_id: str | None = None,
        tab: str | None = None,
        limit: int = 100,
    ) -> dict[str, Any]:
        """Build full per-user and per-tab activity report over the trailing `days` window."""
        await self.flush()
        from src.auth.service import SessionRecord, UserRecord, display_username

        day_list = _day_range(days)
        since_day = day_list[0]
        today = day_list[-1]
        since_utc = _window_start_utc(since_day)
        now = utcnow()
        clean_limit = max(1, min(500, int(limit)))

        async with self._session() as session:
            users = list(await session.scalars(select(UserRecord).order_by(UserRecord.created_at.desc())))
            session_counts = dict(
                (
                    await session.execute(
                        select(SessionRecord.user_id, func.count(SessionRecord.id))
                        .where(SessionRecord.expires_at > now)
                        .group_by(SessionRecord.user_id)
                    )
                ).all()
            )
            daily_rows = list(
                await session.scalars(
                    select(UserDailyUsageRecord).where(UserDailyUsageRecord.day >= since_day)
                )
            )
            last_overall = dict(
                (
                    await session.execute(
                        select(UserDailyUsageRecord.user_id, func.max(UserDailyUsageRecord.last_at))
                        .group_by(UserDailyUsageRecord.user_id)
                    )
                ).all()
            )

            ev_stmt = select(UserActivityEventRecord).where(UserActivityEventRecord.created_at >= since_utc)
            if user_id:
                ev_stmt = ev_stmt.where(UserActivityEventRecord.user_id == user_id)
            if tab:
                ev_stmt = ev_stmt.where(UserActivityEventRecord.tab == tab)
            ev_stmt = ev_stmt.order_by(UserActivityEventRecord.created_at.desc(), UserActivityEventRecord.id.desc()).limit(
                clean_limit
            )
            events = list(await session.scalars(ev_stmt))

        user_map = {u.id: u for u in users}
        tab_agg: dict[str, dict[str, Any]] = {
            t.id: {
                "tab": t.id,
                "label": t.label,
                "color": t.color,
                "launches": 0,
                "launches_today": 0,
                "mutations": 0,
                "requests": 0,
                "limit_hits": 0,
                "users": set(),
            }
            for t in APP_TABS
        }
        day_agg: dict[str, dict[str, Any]] = {
            d: {"day": d, "launches": 0, "mutations": 0, "requests": 0, "limit_hits": 0, "users": set()}
            for d in day_list
        }
        per_user_totals: dict[str, dict[str, Any]] = {}
        per_user_tabs: dict[str, dict[str, dict[str, int]]] = {}
        active_users_set: set[str] = set()

        total_launches = 0
        total_launches_today = 0
        total_mutations = 0
        total_requests = 0
        total_limit_hits = 0

        for r in daily_rows:
            if r.day not in day_agg or r.tab not in tab_agg:
                continue
            has_activity = (r.launches + r.mutations + r.requests + r.limit_hits) > 0
            if has_activity:
                active_users_set.add(r.user_id)
                day_agg[r.day]["users"].add(r.user_id)
                tab_agg[r.tab]["users"].add(r.user_id)

            total_launches += r.launches
            total_mutations += r.mutations
            total_requests += r.requests
            total_limit_hits += r.limit_hits
            if r.day == today:
                total_launches_today += r.launches

            ta = tab_agg[r.tab]
            ta["launches"] += r.launches
            ta["mutations"] += r.mutations
            ta["requests"] += r.requests
            ta["limit_hits"] += r.limit_hits
            if r.day == today:
                ta["launches_today"] += r.launches

            da = day_agg[r.day]
            da["launches"] += r.launches
            da["mutations"] += r.mutations
            da["requests"] += r.requests
            da["limit_hits"] += r.limit_hits

            ut = per_user_totals.setdefault(
                r.user_id,
                {"launches": 0, "launches_today": 0, "mutations": 0, "requests": 0, "limit_hits": 0},
            )
            ut["launches"] += r.launches
            ut["mutations"] += r.mutations
            ut["requests"] += r.requests
            ut["limit_hits"] += r.limit_hits
            if r.day == today:
                ut["launches_today"] += r.launches

            utt = per_user_tabs.setdefault(r.user_id, {}).setdefault(
                r.tab,
                {"launches": 0, "launches_today": 0, "requests": 0},
            )
            utt["launches"] += r.launches
            utt["requests"] += r.requests
            if r.day == today:
                utt["launches_today"] += r.launches

        by_tab_out = [
            {
                "tab": item["tab"],
                "label": item["label"],
                "color": item["color"],
                "launches": item["launches"],
                "launches_today": item["launches_today"],
                "mutations": item["mutations"],
                "requests": item["requests"],
                "limit_hits": item["limit_hits"],
                "unique_users": len(item["users"]),
            }
            for item in tab_agg.values()
            if (item["launches"] + item["mutations"] + item["requests"] + item["limit_hits"]) > 0
        ]
        by_tab_out.sort(key=lambda x: (-x["launches"], -x["requests"], TAB_ORDER[x["tab"]]))

        daily_out = [
            {
                "day": d["day"],
                "launches": d["launches"],
                "mutations": d["mutations"],
                "requests": d["requests"],
                "limit_hits": d["limit_hits"],
                "active_users": len(d["users"]),
            }
            for d in day_agg.values()
        ]

        users_out: list[dict[str, Any]] = []
        for u in users:
            ut = per_user_totals.get(
                u.id,
                {"launches": 0, "launches_today": 0, "mutations": 0, "requests": 0, "limit_hits": 0},
            )
            limits_map = {} if u.role == "admin" else parse_tab_limits(u.tab_limits_json)
            allowed_tabs = None if u.role == "admin" else parse_allowed_tabs(u.allowed_tabs_json)
            raw_tabs = per_user_tabs.get(u.id, {})
            # Include both active tabs and any tab with an explicit daily limit so quotas remain visible at 0/N
            tab_keys = set(raw_tabs) | set(limits_map)
            user_by_tab = []
            for tk in tab_keys:
                spec = TAB_BY_ID.get(tk)
                if spec is None:
                    continue
                stats = raw_tabs.get(tk, {"launches": 0, "launches_today": 0, "requests": 0})
                user_by_tab.append(
                    {
                        "tab": tk,
                        "label": spec.label,
                        "color": spec.color,
                        "launches": stats["launches"],
                        "launches_today": stats["launches_today"],
                        "requests": stats["requests"],
                        "limit": limits_map.get(tk),
                    }
                )
            user_by_tab.sort(key=lambda x: (-x["launches"], -x["requests"], TAB_ORDER[x["tab"]]))

            uname = display_username(u)
            last_at = last_overall.get(u.id)
            users_out.append(
                {
                    "user_id": u.id,
                    "username": uname,
                    "email": u.email,
                    "raw_avatar_url": u.avatar_url,
                    "role": "admin" if u.role == "admin" else "user",
                    "is_active": u.is_active,
                    "allowed_tabs": allowed_tabs,
                    "tab_limits": limits_map,
                    "active_sessions": int(session_counts.get(u.id, 0)),
                    "last_active_at": last_at,
                    "launches": ut["launches"],
                    "launches_today": ut["launches_today"],
                    "mutations": ut["mutations"],
                    "requests": ut["requests"],
                    "limit_hits": ut["limit_hits"],
                    "by_tab": user_by_tab,
                }
            )

        users_out.sort(
            key=lambda x: (
                -x["launches"],
                -x["launches_today"],
                -x["requests"],
                -(x["last_active_at"].timestamp() if x["last_active_at"] else 0.0),
                x["username"],
            )
        )

        recent_out: list[dict[str, Any]] = []
        for ev in events:
            u = user_map.get(ev.user_id)
            spec = TAB_BY_ID.get(ev.tab)
            recent_out.append(
                {
                    "id": ev.id,
                    "user_id": ev.user_id,
                    "username": display_username(u) if u else ev.user_id,
                    "tab": ev.tab,
                    "tab_label": spec.label if spec else ev.tab,
                    "tab_color": spec.color if spec else "#6e7581",
                    "kind": ev.kind,
                    "action": ev.action,
                    "method": ev.method,
                    "path": ev.path,
                    "created_at": ev.created_at,
                }
            )

        return {
            "days": len(day_list),
            "today": today,
            "tz": "Europe/Moscow",
            "tabs": [
                {
                    "id": t.id,
                    "label": t.label,
                    "group": t.group,
                    "routes": list(t.routes),
                    "color": t.color,
                    "dev": t.dev,
                }
                for t in APP_TABS
            ],
            "totals": {
                "active_users": len(active_users_set),
                "total_users": len(users),
                "launches": total_launches,
                "launches_today": total_launches_today,
                "mutations": total_mutations,
                "requests": total_requests,
                "limit_hits": total_limit_hits,
            },
            "by_tab": by_tab_out,
            "daily": daily_out,
            "users": users_out,
            "recent": recent_out,
        }
