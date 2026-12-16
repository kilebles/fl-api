"""LOKI Remake domain service: analyses, reusable templates, async jobs, R2 archival, and cost/timing analytics."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import math
import mimetypes
import re
import secrets
import time
import uuid
from datetime import datetime, timedelta
from typing import Any

import httpx
from loguru import logger
from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text, select
from sqlalchemy.orm import Mapped, mapped_column

from src.auth.service import UserRecord, display_username
from src.core.db import Base, Database
from src.core.settings import Settings
from src.remake.client import LokiApiError, LokiClient, LokiNotConfiguredError
from src.storage.objects import ObjectStore

MAX_VIDEO_BYTES = 80 * 1024 * 1024  # 80 MB (safe under Cloudflare 100 MB limit)
MAX_PEOPLE = 3
REMAKE_KEY_PREFIX = "rk_"
COST_RECONCILE_MIN_AGE_SEC = 65.0
COST_RECONCILE_MAX_AGE_SEC = 210.0
ALLOWED_VIDEO_EXTS = {".mp4", ".mov", ".webm", ".m4v"}
ALLOWED_PRESETS = {"auto", "fusion_4st", "v11_8st"}
ALLOWED_SHORT_EDGES = {480, 736}
ACTIVE_STAGES = ("queued", "preprocessing", "prompting", "rendering", "downloading")
POLL_INTERVAL_SEC = 8.0
_SLUG_RE = re.compile(r"[^a-z0-9-]+")


def _person_area(item: dict[str, Any]) -> float | None:
    bbox = item.get("bbox")
    if not isinstance(bbox, (list, tuple)) or len(bbox) < 4:
        return None
    try:
        return max(0.0, float(bbox[2]) * float(bbox[3]))
    except (TypeError, ValueError):
        return None


def _person_prominence(item: dict[str, Any]) -> float:
    appearances = max(1, int(item.get("appearances") or 0))
    area = _person_area(item)
    if area is not None:
        return float(appearances) * math.sqrt(max(1e-6, area))
    ratio = float(item.get("screen_time_ratio") or 0.0)
    return float(appearances) + ratio


def _select_top_people(items: list[dict[str, Any]], max_people: int = MAX_PEOPLE) -> list[dict[str, Any]]:
    """Keep up to `max_people` largest and most prominent people, filtering tiny extras."""
    if not items:
        return []
    ranked = sorted(
        items,
        key=lambda p: (
            _person_prominence(p),
            _person_area(p) or 0.0,
            int(p.get("appearances") or 0),
        ),
        reverse=True,
    )
    lead = ranked[0]
    top_area = _person_area(lead)
    top_prom = _person_prominence(lead)

    kept: list[dict[str, Any]] = [lead]
    for candidate in ranked[1:]:
        area = _person_area(candidate)
        prom = _person_prominence(candidate)
        if top_area is not None and top_area > 0.0 and area is not None:
            if area < top_area * 0.12:
                continue
            if top_prom > 0.0 and prom < top_prom * 0.15:
                continue
        kept.append(candidate)

    cap = max(1, min(int(max_people), MAX_PEOPLE))
    return kept[:cap]


class RemakeError(ValueError):
    """Domain validation error in LOKI Remake operations."""

    def __init__(self, message: str, *, error_code: str = "internal_error") -> None:
        super().__init__(message)
        self.error_code = error_code


def classify_remake_error_code(error_text: str | None) -> str:
    """Map raw failure diagnostics to one of 4 stable API error codes."""
    text = (error_text or "").lower()
    if any(
        kw in text
        for kw in (
            "moderation",
            "prohibited_content",
            "prohibited",
            "safety",
            "nsfw",
            "content policy",
            "policy violation",
            "модерац",
        )
    ):
        return "moderation"
    if any(
        kw in text
        for kw in (
            "не найдено лиц",
            "person not found",
            "no face",
            "no person",
            "unknown target_person_id",
            "главных персонажей",
        )
    ):
        return "person_not_found"
    if any(
        kw in text
        for kw in (
            "меньше персонажей",
            "too many",
            "fewer people",
            "от 1 до 3 портретных",
            "between 1 and 3 reference",
            "совпадать с количеством фото",
        )
    ):
        return "too_many_refs"
    return "internal_error"


class RemakeNotFoundError(LookupError):
    """Requested analysis, template, or job does not exist."""


class RemakeApiKeyRecord(Base):
    __tablename__ = "remake_api_keys"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    company_name: Mapped[str] = mapped_column(String(120))
    key_prefix: Mapped[str] = mapped_column(String(24), index=True)
    key_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, index=True)
    webhook_url: Mapped[str | None] = mapped_column(String(500), nullable=True, default=None)
    webhook_secret: Mapped[str | None] = mapped_column(String(128), nullable=True, default=None)
    note: Mapped[str] = mapped_column(String(300), default="")
    created_by_user_id: Mapped[str | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), index=True, nullable=True, default=None
    )
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True, default=None)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now, index=True)


class RemakeAnalysisRecord(Base):
    __tablename__ = "remake_analyses"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    loki_analysis_id: Mapped[str] = mapped_column(String(64), index=True)
    owner_user_id: Mapped[str | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), index=True, default=None
    )
    api_key_id: Mapped[str | None] = mapped_column(
        ForeignKey("remake_api_keys.id", ondelete="SET NULL"), index=True, nullable=True, default=None
    )
    client_name: Mapped[str | None] = mapped_column(String(120), nullable=True, default=None)
    title: Mapped[str] = mapped_column(String(160), default="")
    source_r2_key: Mapped[str] = mapped_column(String(300))
    source_filename: Mapped[str] = mapped_column(String(200), default="clip.mp4")
    source_mb: Mapped[float | None] = mapped_column(Float, default=None)
    width: Mapped[int] = mapped_column(Integer, default=0)
    height: Mapped[int] = mapped_column(Integer, default=0)
    fps: Mapped[float] = mapped_column(Float, default=0.0)
    duration_sec: Mapped[float] = mapped_column(Float, default=0.0)
    has_audio: Mapped[bool] = mapped_column(Boolean, default=True)
    people_json: Mapped[str] = mapped_column(Text, default="[]")
    analyze_sec: Mapped[float | None] = mapped_column(Float, default=None)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now, index=True)


class RemakeTemplateRecord(Base):
    __tablename__ = "remake_templates"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    slug: Mapped[str] = mapped_column(String(80), unique=True, index=True)
    title: Mapped[str] = mapped_column(String(160))
    category: Mapped[str] = mapped_column(String(64), default="Вирусные")
    analysis_id: Mapped[str] = mapped_column(ForeignKey("remake_analyses.id", ondelete="CASCADE"), index=True)
    owner_user_id: Mapped[str | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), index=True, default=None
    )
    preview_r2_key: Mapped[str | None] = mapped_column(String(300), default=None)
    preview_job_id: Mapped[str | None] = mapped_column(String(32), default=None)
    is_public: Mapped[bool] = mapped_column(Boolean, default=True)
    uses_count: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now, index=True)


class RemakeJobRecord(Base):
    __tablename__ = "remake_jobs"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    loki_job_id: Mapped[str | None] = mapped_column(String(64), index=True, default=None)
    analysis_id: Mapped[str | None] = mapped_column(
        ForeignKey("remake_analyses.id", ondelete="SET NULL"), index=True, default=None
    )
    template_id: Mapped[str | None] = mapped_column(
        ForeignKey("remake_templates.id", ondelete="SET NULL"), index=True, default=None
    )
    owner_user_id: Mapped[str | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), index=True, default=None
    )
    api_key_id: Mapped[str | None] = mapped_column(
        ForeignKey("remake_api_keys.id", ondelete="SET NULL"), index=True, nullable=True, default=None
    )
    client_name: Mapped[str | None] = mapped_column(String(120), nullable=True, default=None)
    external_job_id: Mapped[str | None] = mapped_column(String(128), index=True, nullable=True, default=None)
    client_webhook_url: Mapped[str | None] = mapped_column(String(500), nullable=True, default=None)
    title: Mapped[str] = mapped_column(String(160), default="")
    preset_requested: Mapped[str] = mapped_column(String(32), default="auto")
    preset_resolved: Mapped[str | None] = mapped_column(String(32), default=None)
    short_edge: Mapped[int] = mapped_column(Integer, default=736)
    seed: Mapped[int | None] = mapped_column(Integer, default=None)
    use_cache: Mapped[bool] = mapped_column(Boolean, default=True)
    targets_count: Mapped[int] = mapped_column(Integer, default=1)
    targets_json: Mapped[str] = mapped_column(Text, default="[]")

    stage: Mapped[str] = mapped_column(String(32), default="queued", index=True)
    step: Mapped[int | None] = mapped_column(Integer, default=None)
    total_steps: Mapped[int | None] = mapped_column(Integer, default=None)
    message: Mapped[str | None] = mapped_column(String(300), default=None)
    error: Mapped[str | None] = mapped_column(Text, default=None)
    error_code: Mapped[str | None] = mapped_column(String(32), nullable=True, default=None)

    deduplicated: Mapped[bool] = mapped_column(Boolean, default=False)
    cache_hit: Mapped[bool] = mapped_column(Boolean, default=False)
    gpu_name: Mapped[str | None] = mapped_column(String(64), default=None)

    est_cost_usd: Mapped[float | None] = mapped_column(Float, default=None)
    gpu_active_sec: Mapped[float | None] = mapped_column(Float, nullable=True, default=None)
    gpu_boot_sec: Mapped[float | None] = mapped_column(Float, nullable=True, default=None)
    gpu_idle_sec: Mapped[float | None] = mapped_column(Float, nullable=True, default=None)
    cost_breakdown_json: Mapped[str | None] = mapped_column(Text, nullable=True, default=None)
    cost_finalized: Mapped[bool | None] = mapped_column(Boolean, nullable=True, default=False)
    qa_rating: Mapped[int | None] = mapped_column(Integer, nullable=True, default=None)
    qa_note: Mapped[str | None] = mapped_column(String(500), nullable=True, default=None)
    duration_sec: Mapped[float | None] = mapped_column(Float, default=None)
    output_mb: Mapped[float | None] = mapped_column(Float, default=None)

    # Detailed end-to-end timing telemetry (click -> ready in R2)
    clicked_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now, index=True)
    submitted_at: Mapped[datetime | None] = mapped_column(DateTime, default=None)
    render_done_at: Mapped[datetime | None] = mapped_column(DateTime, default=None)
    ready_at: Mapped[datetime | None] = mapped_column(DateTime, default=None)
    submit_sec: Mapped[float | None] = mapped_column(Float, default=None)
    loki_elapsed_sec: Mapped[float | None] = mapped_column(Float, default=None)
    download_r2_sec: Mapped[float | None] = mapped_column(Float, default=None)
    total_e2e_sec: Mapped[float | None] = mapped_column(Float, default=None)

    result_r2_key: Mapped[str | None] = mapped_column(String(300), default=None)
    share_slug: Mapped[str] = mapped_column(String(32), unique=True, index=True)
    is_shared: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now, index=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)


def _hash_api_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.strip().encode("utf-8")).hexdigest()


def _parse_cost_breakdown(raw_json: str | None) -> dict[str, float] | None:
    if not raw_json:
        return None
    try:
        data = json.loads(raw_json)
        if isinstance(data, dict):
            return {str(k): round(float(v), 4) for k, v in data.items() if v is not None}
    except Exception:
        pass
    return None


def _safe_ext(filename: str) -> str:
    clean = (filename or "").strip().lower()
    for ext in ALLOWED_VIDEO_EXTS:
        if clean.endswith(ext):
            return ext
    return ""


def _validate_r2_ref_key(key: str) -> str:
    cleaned = key.strip()
    if not cleaned or ".." in cleaned or cleaned.startswith("/"):
        raise RemakeError("Некорректный ключ референс-изображения")
    allowed_prefixes = ("inputs/", "avatars/", "remake/")
    if not cleaned.startswith(allowed_prefixes):
        raise RemakeError("Референс-изображение должно быть загружено на сервер")
    return cleaned


def _make_slug(title: str) -> str:
    base = _SLUG_RE.sub("-", title.strip().lower()).strip("-")[:40]
    suffix = secrets.token_hex(3)
    return f"{base}-{suffix}" if base else f"tpl-{suffix}"


def _percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = int(round((len(s) - 1) * p))
    idx = max(0, min(len(s) - 1, idx))
    return round(s[idx], 2)


class RemakeService:
    """Orchestrates LOKI Remake API calls, R2 persistence, webhooks, polling, and cost/timing analytics."""

    def __init__(
        self,
        db: Database,
        objects: ObjectStore,
        settings: Settings,
        client: LokiClient | None = None,
    ) -> None:
        self._db = db
        self._objects = objects
        self._settings = settings
        self.client = client or LokiClient(
            base_url=settings.loki_api_url,
            token=settings.loki_api_token,
            webhook_secret=settings.loki_webhook_secret,
        )
        self._poll_task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()
        self._downloading_ids: set[str] = set()
        self._background_tasks: set[asyncio.Task[Any]] = set()

    def _session(self):
        return self._db.session()

    def _webhook_url(self) -> str | None:
        if not self.client.webhook_enabled:
            return None
        if self._settings.loki_webhook_public_url.strip():
            return self._settings.loki_webhook_public_url.strip()
        fe = self._settings.frontend_url.strip().rstrip("/")
        if fe.startswith("https://"):
            return f"{fe}/api/webhooks/loki"
        return None

    async def start(self) -> None:
        self._stop_event.clear()
        self._poll_task = asyncio.create_task(self._poll_loop(), name="remake-poller")

    async def stop(self) -> None:
        self._stop_event.set()
        if self._poll_task is not None:
            self._poll_task.cancel()
            try:
                await self._poll_task
            except asyncio.CancelledError:
                pass
            self._poll_task = None
        for task in list(self._background_tasks):
            task.cancel()

    def _spawn(self, coro) -> None:
        task = asyncio.create_task(coro)
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    # ------------------------------------------------------------------
    # Serialization helpers
    # ------------------------------------------------------------------

    def _serialize_people(self, raw_json: str) -> list[dict[str, Any]]:
        try:
            items = json.loads(raw_json or "[]")
        except Exception:
            return []
        out: list[dict[str, Any]] = []
        for p in items:
            if not isinstance(p, dict):
                continue
            r2_key = p.get("avatar_r2_key")
            out.append(
                {
                    "person_id": str(p.get("person_id") or ""),
                    "label": str(p.get("label") or ""),
                    "description_en": str(p.get("description_en") or ""),
                    "avatar_url": self._objects.url(r2_key) if r2_key else None,
                    "appearances": int(p.get("appearances") or 0),
                    "screen_time_ratio": float(p.get("screen_time_ratio") or 0.0),
                    "bbox": p.get("bbox") if isinstance(p.get("bbox"), list) else [],
                }
            )
        return _select_top_people(out, max_people=MAX_PEOPLE)

    def _serialize_analysis(self, rec: RemakeAnalysisRecord) -> dict[str, Any]:
        return {
            "id": rec.id,
            "loki_analysis_id": rec.loki_analysis_id,
            "title": rec.title or rec.source_filename,
            "source_url": self._objects.url(rec.source_r2_key),
            "source_mb": rec.source_mb,
            "width": rec.width,
            "height": rec.height,
            "fps": rec.fps,
            "duration_sec": rec.duration_sec,
            "has_audio": bool(rec.has_audio),
            "analyze_sec": rec.analyze_sec,
            "people": self._serialize_people(rec.people_json),
            "created_at": rec.created_at,
        }

    def _serialize_template(
        self,
        tpl: RemakeTemplateRecord,
        analysis: RemakeAnalysisRecord,
    ) -> dict[str, Any]:
        return {
            "id": tpl.id,
            "slug": tpl.slug,
            "title": tpl.title,
            "category": tpl.category or "Вирусные",
            "analysis_id": tpl.analysis_id,
            "is_public": bool(tpl.is_public),
            "uses_count": int(tpl.uses_count or 0),
            "source_url": self._objects.url(analysis.source_r2_key),
            "preview_url": self._objects.url(tpl.preview_r2_key) if tpl.preview_r2_key else None,
            "preview_job_id": tpl.preview_job_id,
            "has_preview": bool(tpl.preview_r2_key),
            "width": analysis.width,
            "height": analysis.height,
            "duration_sec": analysis.duration_sec,
            "people": self._serialize_people(analysis.people_json),
            "created_at": tpl.created_at,
        }

    def _serialize_job(
        self,
        job: RemakeJobRecord,
        users_by_id: dict[str, UserRecord] | None = None,
        frontend_base: str = "",
        analyses_by_id: dict[str, RemakeAnalysisRecord] | None = None,
    ) -> dict[str, Any]:
        owner = users_by_id.get(job.owner_user_id) if (users_by_id and job.owner_user_id) else None
        try:
            targets = json.loads(job.targets_json or "[]")
        except Exception:
            targets = []
        ref_urls: list[dict[str, str]] = []
        for t in targets:
            if not isinstance(t, dict):
                continue
            rkey = str(t.get("ref_image_key") or "").strip()
            if rkey:
                ref_urls.append(
                    {
                        "person_id": str(t.get("person_id") or ""),
                        "url": self._objects.url(rkey),
                    }
                )
        analysis = analyses_by_id.get(job.analysis_id) if (analyses_by_id and job.analysis_id) else None
        source_url = self._objects.url(analysis.source_r2_key) if analysis and analysis.source_r2_key else None
        result_url = self._objects.url(job.result_r2_key) if job.result_r2_key else None
        download_name = f"remake_{job.id[:8]}.mp4"
        download_url = self._objects.url(job.result_r2_key, download_name=download_name) if job.result_r2_key else None
        share_url = f"{frontend_base.rstrip('/')}/r/{job.share_slug}" if (job.is_shared and frontend_base) else None
        client_label = job.client_name or (display_username(owner) if owner else None) or "Админка"
        return {
            "id": job.id,
            "loki_job_id": job.loki_job_id,
            "analysis_id": job.analysis_id,
            "template_id": job.template_id,
            "owner_user_id": job.owner_user_id,
            "owner_username": display_username(owner) if owner else None,
            "api_key_id": job.api_key_id,
            "client_name": client_label,
            "external_job_id": job.external_job_id,
            "title": job.title or f"Ремейк {job.id[:6]}",
            "preset_requested": job.preset_requested,
            "preset_resolved": job.preset_resolved,
            "short_edge": job.short_edge,
            "seed": job.seed,
            "use_cache": bool(job.use_cache),
            "targets_count": int(job.targets_count or 0),
            "targets": targets,
            "source_url": source_url,
            "ref_urls": ref_urls,
            "stage": job.stage,
            "step": job.step,
            "total_steps": job.total_steps,
            "message": job.message,
            "error": job.error,
            "deduplicated": bool(job.deduplicated),
            "cache_hit": bool(job.cache_hit),
            "gpu_name": job.gpu_name,
            "est_cost_usd": job.est_cost_usd,
            "gpu_active_sec": job.gpu_active_sec,
            "gpu_boot_sec": job.gpu_boot_sec,
            "gpu_idle_sec": job.gpu_idle_sec,
            "cost_breakdown": _parse_cost_breakdown(job.cost_breakdown_json),
            "cost_finalized": bool(job.cost_finalized),
            "qa_rating": job.qa_rating,
            "qa_note": job.qa_note,
            "duration_sec": job.duration_sec,
            "output_mb": job.output_mb,
            "clicked_at": job.clicked_at,
            "submitted_at": job.submitted_at,
            "render_done_at": job.render_done_at,
            "ready_at": job.ready_at,
            "submit_sec": job.submit_sec,
            "loki_elapsed_sec": job.loki_elapsed_sec,
            "download_r2_sec": job.download_r2_sec,
            "total_e2e_sec": job.total_e2e_sec,
            "result_url": result_url,
            "download_url": download_url,
            "share_slug": job.share_slug,
            "is_shared": bool(job.is_shared),
            "share_url": share_url,
            "created_at": job.created_at,
        }

    @staticmethod
    def serialize_partner_analysis(data: dict[str, Any]) -> dict[str, Any]:
        """Serialize analysis metadata for external API callers without upstream details."""
        out = dict(data)
        out.pop("loki_analysis_id", None)
        out.pop("source_url", None)
        ana_id = str(out.get("id") or "")
        people: list[dict[str, Any]] = []
        for p in out.get("people") or []:
            if not isinstance(p, dict):
                continue
            item = dict(p)
            pid = str(item.get("person_id") or "")
            item["avatar_url"] = (
                f"/api/v1/remake/analyses/{ana_id}/people/{pid}.jpg"
                if item.get("avatar_url") and ana_id and pid
                else None
            )
            people.append(item)
        out["people"] = people
        return out

    @staticmethod
    def serialize_partner_job(job: RemakeJobRecord, *, deduplicated: bool | None = None) -> dict[str, Any]:
        """Serialize job status and factual compute cost telemetry for external API callers."""
        is_done = job.stage == "done" and bool(job.result_r2_key)
        is_failed = job.stage == "failed"
        resolved_code = (
            (job.error_code or classify_remake_error_code(job.error)) if is_failed else None
        )
        return {
            "job_id": job.id,
            "external_job_id": job.external_job_id,
            "analysis_id": job.analysis_id,
            "preset": job.preset_resolved or job.preset_requested,
            "short_edge": job.short_edge,
            "stage": job.stage,
            "step": int(job.step or 0),
            "total_steps": int(job.total_steps or 0),
            "message": job.message or "",
            "duration_sec": job.duration_sec,
            "output_mb": job.output_mb,
            "elapsed_sec": job.total_e2e_sec,
            "est_cost_usd": job.est_cost_usd,
            "gpu_active_sec": job.gpu_active_sec,
            "gpu_boot_sec": job.gpu_boot_sec,
            "gpu_idle_sec": job.gpu_idle_sec,
            "cost_breakdown": _parse_cost_breakdown(job.cost_breakdown_json),
            "cost_finalized": bool(job.cost_finalized),
            "cache_hit": bool(job.cache_hit),
            "deduplicated": bool(job.deduplicated) if deduplicated is None else deduplicated,
            "status_url": f"/api/v1/remake/jobs/{job.id}",
            "result_url": f"/api/v1/remake/jobs/{job.id}/result.mp4" if is_done else None,
            "error": job.error,
            "error_code": resolved_code,
            "created_at": job.created_at,
            "ready_at": job.ready_at,
        }

    # ------------------------------------------------------------------
    # B2B Partner API Keys
    # ------------------------------------------------------------------

    @staticmethod
    def _serialize_api_key(
        rec: RemakeApiKeyRecord,
        stats: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        st = stats or {}
        total_jobs = int(st.get("total_jobs") or 0)
        done_jobs = int(st.get("done_jobs") or 0)
        failed_jobs = int(st.get("failed_jobs") or 0)
        total_cost = round(float(st.get("total_cost_usd") or 0.0), 4)
        cost_n = int(st.get("cost_n") or 0)
        return {
            "id": rec.id,
            "company_name": rec.company_name,
            "key_prefix": rec.key_prefix,
            "is_active": bool(rec.is_active),
            "webhook_url": rec.webhook_url,
            "has_webhook_secret": bool(rec.webhook_secret),
            "note": rec.note or "",
            "last_used_at": rec.last_used_at,
            "created_at": rec.created_at,
            "total_jobs": total_jobs,
            "done_jobs": done_jobs,
            "failed_jobs": failed_jobs,
            "total_cost_usd": total_cost,
            "avg_cost_usd": round(total_cost / cost_n, 4) if cost_n else 0.0,
        }

    async def create_api_key(
        self,
        *,
        company_name: str,
        created_by_user_id: str | None,
        webhook_url: str | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        clean_name = company_name.strip()[:120]
        if not clean_name:
            raise RemakeError("Укажите название компании")
        clean_wh = (webhook_url or "").strip()[:500] or None
        if clean_wh and not (clean_wh.startswith("https://") or clean_wh.startswith("http://")):
            raise RemakeError("Webhook URL должен начинаться с http:// или https://")
        raw_key = f"{REMAKE_KEY_PREFIX}{secrets.token_hex(16)}"
        wh_secret = f"rkwh_{secrets.token_hex(24)}"
        rec = RemakeApiKeyRecord(
            id=uuid.uuid4().hex[:16],
            company_name=clean_name,
            key_prefix=raw_key[:11],
            key_hash=_hash_api_key(raw_key),
            is_active=True,
            webhook_url=clean_wh,
            webhook_secret=wh_secret,
            note=(note or "").strip()[:300],
            created_by_user_id=created_by_user_id,
            created_at=datetime.now(),
        )
        async with self._session() as session:
            session.add(rec)
            await session.commit()
        return {
            **self._serialize_api_key(rec),
            "api_key": raw_key,
            "webhook_secret": wh_secret,
        }

    async def authenticate_api_key(self, raw_token: str) -> RemakeApiKeyRecord | None:
        token = (raw_token or "").strip()
        if not token.startswith(REMAKE_KEY_PREFIX) or len(token) < 16:
            return None
        key_hash = _hash_api_key(token)
        async with self._session() as session:
            rec = await session.scalar(
                select(RemakeApiKeyRecord).where(RemakeApiKeyRecord.key_hash == key_hash)
            )
            if rec is None or not rec.is_active:
                return None
            rec.last_used_at = datetime.now()
            await session.commit()
            return rec

    async def list_api_keys(self) -> list[dict[str, Any]]:
        async with self._session() as session:
            keys = list(
                await session.scalars(select(RemakeApiKeyRecord).order_by(RemakeApiKeyRecord.created_at.desc()))
            )
            if not keys:
                return []
            k_ids = [k.id for k in keys]
            jobs = list(
                await session.scalars(select(RemakeJobRecord).where(RemakeJobRecord.api_key_id.in_(k_ids)))
            )
        stats_map: dict[str, dict[str, Any]] = {}
        for j in jobs:
            if not j.api_key_id:
                continue
            b = stats_map.setdefault(
                j.api_key_id,
                {"total_jobs": 0, "done_jobs": 0, "failed_jobs": 0, "total_cost_usd": 0.0, "cost_n": 0},
            )
            b["total_jobs"] += 1
            if j.stage == "done":
                b["done_jobs"] += 1
            elif j.stage == "failed":
                b["failed_jobs"] += 1
            if j.est_cost_usd is not None:
                b["total_cost_usd"] += float(j.est_cost_usd)
                b["cost_n"] += 1
        return [self._serialize_api_key(k, stats_map.get(k.id)) for k in keys]

    async def update_api_key(
        self,
        key_id: str,
        *,
        company_name: str | None = None,
        is_active: bool | None = None,
        webhook_url: str | None = None,
        note: str | None = None,
    ) -> dict[str, Any]:
        async with self._session() as session:
            rec = await session.get(RemakeApiKeyRecord, key_id)
            if rec is None:
                raise RemakeNotFoundError(key_id)
            if company_name is not None:
                clean = company_name.strip()[:120]
                if not clean:
                    raise RemakeError("Название компании не может быть пустым")
                rec.company_name = clean
            if is_active is not None:
                rec.is_active = bool(is_active)
            if webhook_url is not None:
                clean_wh = webhook_url.strip()[:500] or None
                if clean_wh and not (clean_wh.startswith("https://") or clean_wh.startswith("http://")):
                    raise RemakeError("Webhook URL должен начинаться с http:// или https://")
                rec.webhook_url = clean_wh
            if note is not None:
                rec.note = note.strip()[:300]
            await session.commit()
        all_keys = await self.list_api_keys()
        for item in all_keys:
            if item["id"] == key_id:
                return item
        return self._serialize_api_key(rec)

    async def delete_api_key(self, key_id: str) -> None:
        async with self._session() as session:
            rec = await session.get(RemakeApiKeyRecord, key_id)
            if rec is None:
                raise RemakeNotFoundError(key_id)
            await session.delete(rec)
            await session.commit()

    # ------------------------------------------------------------------
    # Step 1: Analyze video & archive source + avatars in R2
    # ------------------------------------------------------------------

    async def analyze_video(
        self,
        *,
        owner_user_id: str | None,
        video_bytes: bytes,
        filename: str,
        title: str | None = None,
        max_people: int = MAX_PEOPLE,
        api_key_id: str | None = None,
        client_name: str | None = None,
    ) -> dict[str, Any]:
        if not video_bytes:
            raise RemakeError("Файл видео пустой")
        if len(video_bytes) > MAX_VIDEO_BYTES:
            raise RemakeError(f"Видео слишком большое (максимум {MAX_VIDEO_BYTES // (1024 * 1024)} МБ)")
        ext = _safe_ext(filename)
        if not ext:
            raise RemakeError("Поддерживаются только видеофайлы .mp4, .mov, .webm, .m4v")

        effective_max = max(1, min(int(max_people), MAX_PEOPLE))
        local_id = uuid.uuid4().hex[:16]
        source_r2_key = f"remake/sources/{local_id}{ext}"
        t0 = time.monotonic()

        # Store source in R2 so templates and re-analysis never depend on Modal's 24h TTL
        await self._objects.put(video_bytes, source_r2_key, f"{local_id}{ext}")

        loki_resp = await self.client.analyze_upload(
            video_bytes,
            filename or f"{local_id}{ext}",
            max_people=effective_max,
        )
        loki_analysis_id = str(loki_resp.get("analysis_id") or "")
        if not loki_analysis_id:
            raise RemakeError("LOKI API не вернул analysis_id")

        people_out: list[dict[str, Any]] = []
        for idx, p in enumerate(loki_resp.get("people") or []):
            if not isinstance(p, dict):
                continue
            pid = str(p.get("person_id") or f"person_{idx + 1}")
            avatar_r2_key: str | None = None
            raw_avatar_url = p.get("avatar_url")
            if raw_avatar_url:
                try:
                    img_bytes = await self.client.download_avatar(str(raw_avatar_url))
                    if img_bytes:
                        avatar_r2_key = f"remake/avatars/{local_id}/{pid}.jpg"
                        await self._objects.put(img_bytes, avatar_r2_key, f"{pid}.jpg")
                except Exception as e:
                    logger.warning(f"[remake] failed to archive avatar {pid} for {local_id}: {e}")
            people_out.append(
                {
                    "person_id": pid,
                    "label": str(p.get("label") or pid),
                    "description_en": str(p.get("description_en") or ""),
                    "avatar_r2_key": avatar_r2_key,
                    "appearances": int(p.get("appearances") or 0),
                    "screen_time_ratio": float(p.get("screen_time_ratio") or 0.0),
                    "bbox": p.get("bbox") if isinstance(p.get("bbox"), list) else [],
                }
            )

        people_out = _select_top_people(people_out, max_people=effective_max)
        analyze_sec = round(time.monotonic() - t0, 2)
        clean_title = (title or "").strip()[:160] or (filename or "clip.mp4").rsplit(".", 1)[0][:160]
        rec = RemakeAnalysisRecord(
            id=local_id,
            loki_analysis_id=loki_analysis_id,
            owner_user_id=owner_user_id,
            api_key_id=api_key_id,
            client_name=(client_name or "").strip()[:120] or None,
            title=clean_title,
            source_r2_key=source_r2_key,
            source_filename=(filename or "clip.mp4")[:200],
            source_mb=round(len(video_bytes) / (1024 * 1024), 2),
            width=int(loki_resp.get("width") or 0),
            height=int(loki_resp.get("height") or 0),
            fps=round(float(loki_resp.get("fps") or 0.0), 2),
            duration_sec=round(float(loki_resp.get("duration_sec") or 0.0), 2),
            has_audio=bool(loki_resp.get("has_audio", True)),
            people_json=json.dumps(people_out, ensure_ascii=False),
            analyze_sec=analyze_sec,
            created_at=datetime.now(),
        )
        async with self._session() as session:
            session.add(rec)
            await session.commit()

        logger.info(
            f"[remake] analyzed {local_id} (loki={loki_analysis_id}, people={len(people_out)}, "
            f"dur={rec.duration_sec}s, {analyze_sec}s)"
        )
        return self._serialize_analysis(rec)

    async def get_analysis(self, analysis_id: str) -> dict[str, Any]:
        async with self._session() as session:
            rec = await session.get(RemakeAnalysisRecord, analysis_id)
            if rec is None:
                raise RemakeNotFoundError(analysis_id)
            return self._serialize_analysis(rec)

    async def get_partner_analysis(self, analysis_id: str, *, api_key_id: str) -> dict[str, Any]:
        async with self._session() as session:
            rec = await session.get(RemakeAnalysisRecord, analysis_id)
            if rec is None or rec.api_key_id != api_key_id:
                raise RemakeNotFoundError(analysis_id)
            return self.serialize_partner_analysis(self._serialize_analysis(rec))

    async def get_partner_avatar_bytes(
        self,
        analysis_id: str,
        person_id: str,
        *,
        api_key_id: str,
    ) -> bytes:
        async with self._session() as session:
            rec = await session.get(RemakeAnalysisRecord, analysis_id)
            if rec is None or rec.api_key_id != api_key_id:
                raise RemakeNotFoundError(analysis_id)
            raw_people = rec.people_json
        try:
            items = json.loads(raw_people or "[]")
        except Exception:
            items = []
        avatar_r2_key = None
        for p in items:
            if isinstance(p, dict) and str(p.get("person_id") or "") == person_id:
                avatar_r2_key = p.get("avatar_r2_key")
                break
        if not avatar_r2_key:
            raise RemakeNotFoundError(f"{analysis_id}/{person_id}")
        return await self._objects.get_bytes(str(avatar_r2_key))

    # ------------------------------------------------------------------
    # Templates
    # ------------------------------------------------------------------

    async def list_templates(self) -> list[dict[str, Any]]:
        async with self._session() as session:
            rows = list(
                await session.scalars(
                    select(RemakeTemplateRecord).order_by(
                        RemakeTemplateRecord.uses_count.desc(), RemakeTemplateRecord.created_at.desc()
                    )
                )
            )
            if not rows:
                return []
            a_ids = {r.analysis_id for r in rows}
            analyses = {
                a.id: a
                for a in await session.scalars(
                    select(RemakeAnalysisRecord).where(RemakeAnalysisRecord.id.in_(a_ids))
                )
            }
            return [self._serialize_template(r, analyses[r.analysis_id]) for r in rows if r.analysis_id in analyses]

    async def create_template(
        self,
        *,
        owner_user_id: str | None,
        analysis_id: str,
        title: str,
        category: str = "Вирусные",
        is_public: bool = True,
    ) -> dict[str, Any]:
        clean_title = title.strip()[:160]
        if not clean_title:
            raise RemakeError("Укажите название шаблона")
        async with self._session() as session:
            analysis = await session.get(RemakeAnalysisRecord, analysis_id)
            if analysis is None:
                raise RemakeNotFoundError(analysis_id)
            tpl = RemakeTemplateRecord(
                id=uuid.uuid4().hex[:16],
                slug=_make_slug(clean_title),
                title=clean_title,
                category=(category or "Вирусные").strip()[:64] or "Вирусные",
                analysis_id=analysis.id,
                owner_user_id=owner_user_id,
                is_public=bool(is_public),
                uses_count=0,
                created_at=datetime.now(),
            )
            session.add(tpl)
            await session.commit()
            return self._serialize_template(tpl, analysis)

    async def delete_template(self, template_id: str) -> None:
        async with self._session() as session:
            tpl = await session.get(RemakeTemplateRecord, template_id)
            if tpl is None:
                raise RemakeNotFoundError(template_id)
            await session.delete(tpl)
            await session.commit()

    async def update_template(
        self,
        template_id: str,
        *,
        title: str | None = None,
        category: str | None = None,
        preview_job_id: str | None = None,
        clear_preview: bool = False,
    ) -> dict[str, Any]:
        async with self._session() as session:
            tpl = await session.get(RemakeTemplateRecord, template_id)
            if tpl is None:
                raise RemakeNotFoundError(template_id)
            analysis = await session.get(RemakeAnalysisRecord, tpl.analysis_id)
            if analysis is None:
                raise RemakeNotFoundError(tpl.analysis_id)

            if title is not None:
                clean_title = title.strip()[:160]
                if not clean_title:
                    raise RemakeError("Название шаблона не может быть пустым")
                tpl.title = clean_title
            if category is not None:
                tpl.category = category.strip()[:64] or "Вирусные"
            if clear_preview:
                tpl.preview_r2_key = None
                tpl.preview_job_id = None
            elif preview_job_id is not None:
                job = await session.get(RemakeJobRecord, preview_job_id)
                if job is None or job.stage != "done" or not job.result_r2_key:
                    raise RemakeError("В превью шаблона можно поставить только готовый ремейк")
                tpl.preview_r2_key = job.result_r2_key
                tpl.preview_job_id = job.id

            await session.commit()
            return self._serialize_template(tpl, analysis)

    async def upload_template_preview(
        self,
        template_id: str,
        *,
        video_bytes: bytes,
        filename: str,
    ) -> dict[str, Any]:
        if not video_bytes:
            raise RemakeError("Файл видео пустой")
        if len(video_bytes) > MAX_VIDEO_BYTES:
            raise RemakeError(f"Видео слишком большое (максимум {MAX_VIDEO_BYTES // (1024 * 1024)} МБ)")
        ext = _safe_ext(filename)
        if not ext:
            raise RemakeError("Поддерживаются только видеофайлы .mp4, .mov, .webm, .m4v")

        async with self._session() as session:
            tpl = await session.get(RemakeTemplateRecord, template_id)
            if tpl is None:
                raise RemakeNotFoundError(template_id)
            analysis = await session.get(RemakeAnalysisRecord, tpl.analysis_id)
            if analysis is None:
                raise RemakeNotFoundError(tpl.analysis_id)

            key = f"remake/previews/{tpl.id}_{uuid.uuid4().hex[:8]}{ext}"
            await self._objects.put(video_bytes, key, f"preview{ext}")
            tpl.preview_r2_key = key
            tpl.preview_job_id = None
            await session.commit()
            return self._serialize_template(tpl, analysis)

    # ------------------------------------------------------------------
    # Step 2: Create async Remake job with full timing telemetry
    # ------------------------------------------------------------------

    async def start_job(
        self,
        *,
        owner_user_id: str | None,
        analysis_id: str,
        targets: list[dict[str, str]],
        template_id: str | None = None,
        title: str | None = None,
        preset: str = "auto",
        short_edge: int = 736,
        seed: int | None = None,
        use_cache: bool = True,
        frontend_base: str = "",
        api_key_id: str | None = None,
        client_name: str | None = None,
        external_job_id: str | None = None,
        client_webhook_url: str | None = None,
    ) -> dict[str, Any]:
        clicked_at = datetime.now()
        if not targets or len(targets) > MAX_PEOPLE:
            raise RemakeError("Нужно выбрать от 1 до 3 персонажей для замены")
        if preset not in ALLOWED_PRESETS:
            raise RemakeError("Недопустимый пресет (auto, fusion_4st, v11_8st)")
        if short_edge not in ALLOWED_SHORT_EDGES:
            raise RemakeError("Разрешение short_edge должно быть 480 или 736")

        clean_ext_id = (external_job_id or "").strip()[:128] or None
        clean_wh_url = (client_webhook_url or "").strip()[:500] or None
        if clean_wh_url and not (clean_wh_url.startswith("https://") or clean_wh_url.startswith("http://")):
            raise RemakeError("webhook_url должен начинаться с http:// или https://")

        if api_key_id and clean_ext_id:
            async with self._session() as session:
                existing = await session.scalar(
                    select(RemakeJobRecord).where(
                        RemakeJobRecord.api_key_id == api_key_id,
                        RemakeJobRecord.external_job_id == clean_ext_id,
                    )
                )
                if existing is not None:
                    return self._serialize_job(existing, None, frontend_base) | {"_partner_dedup": True}

        # Validate & load reference portraits from our R2 (prevents SSRF)
        target_person_ids: list[str] = []
        ref_images: list[tuple[str, bytes, str]] = []
        sanitized_targets: list[dict[str, str]] = []
        seen_pids: set[str] = set()

        for t in targets:
            pid = str(t.get("person_id") or "").strip()
            ref_key = _validate_r2_ref_key(str(t.get("ref_image_key") or ""))
            if not pid or pid in seen_pids:
                raise RemakeError("Некорректный или дублирующийся person_id")
            seen_pids.add(pid)
            if not await self._objects.exists(ref_key):
                raise RemakeError("Загруженное фото персонажа не найдено в хранилище")
            img_bytes = await self._objects.get_bytes(ref_key)
            fname = ref_key.rsplit("/", 1)[-1] or f"{pid}.png"
            mime = mimetypes.guess_type(fname)[0] or "image/jpeg"
            target_person_ids.append(pid)
            ref_images.append((fname, img_bytes, mime))
            sanitized_targets.append({"person_id": pid, "ref_image_key": ref_key})

        async with self._session() as session:
            analysis = await session.get(RemakeAnalysisRecord, analysis_id)
            if analysis is None:
                raise RemakeNotFoundError(analysis_id)
            if api_key_id is not None and analysis.api_key_id != api_key_id:
                raise RemakeNotFoundError(analysis_id)
            selectable = self._serialize_people(analysis.people_json)
            if selectable:
                valid_pids = {str(p.get("person_id") or "") for p in selectable}
                for pid in target_person_ids:
                    if pid not in valid_pids:
                        raise RemakeError(
                            "Можно выбрать только до 3 главных персонажей из видео",
                            error_code="person_not_found",
                        )
            tpl: RemakeTemplateRecord | None = None
            if template_id:
                tpl = await session.get(RemakeTemplateRecord, template_id)

            job_id = uuid.uuid4().hex[:16]
            job = RemakeJobRecord(
                id=job_id,
                loki_job_id=None,
                analysis_id=analysis.id,
                template_id=tpl.id if tpl else None,
                owner_user_id=owner_user_id,
                api_key_id=api_key_id,
                client_name=(client_name or "").strip()[:120] or None,
                external_job_id=clean_ext_id,
                client_webhook_url=clean_wh_url,
                title=(title or "").strip()[:160] or (tpl.title if tpl else analysis.title) or f"Ремейк {job_id[:6]}",
                preset_requested=preset,
                short_edge=short_edge,
                seed=seed,
                use_cache=bool(use_cache),
                targets_count=len(sanitized_targets),
                targets_json=json.dumps(sanitized_targets, ensure_ascii=False),
                stage="queued",
                message="Отправка в LOKI Remake...",
                duration_sec=analysis.duration_sec,
                clicked_at=clicked_at,
                share_slug=secrets.token_urlsafe(8).replace("-", "").replace("_", "")[:12],
                is_shared=False,
                created_at=clicked_at,
                updated_at=clicked_at,
            )
            session.add(job)
            if tpl is not None:
                tpl.uses_count = int(tpl.uses_count or 0) + 1
            await session.commit()
            loki_analysis_id = analysis.loki_analysis_id
            source_r2_key = analysis.source_r2_key
            source_filename = analysis.source_filename

        # Call LOKI API (with automatic transparent re-analysis if Modal's 24h analysis expired)
        webhook_url = self._webhook_url()
        try:
            try:
                loki_resp = await self.client.create_job_upload(
                    analysis_id=loki_analysis_id,
                    target_person_ids=target_person_ids,
                    ref_images=ref_images,
                    preset=preset,
                    short_edge=short_edge,
                    seed=seed,
                    webhook_url=webhook_url,
                    external_job_id=job_id,
                    use_cache=use_cache,
                )
            except LokiApiError as e:
                if e.status_code == 404:
                    logger.info(f"[remake] analysis {loki_analysis_id} expired on Modal; re-analyzing from R2")
                    src_bytes = await self._objects.get_bytes(source_r2_key)
                    re_resp = await self.client.analyze_upload(src_bytes, source_filename, max_people=MAX_PEOPLE)
                    new_loki_aid = str(re_resp.get("analysis_id") or "")
                    if not new_loki_aid:
                        raise
                    async with self._session() as session:
                        a_rec = await session.get(RemakeAnalysisRecord, analysis_id)
                        if a_rec is not None:
                            a_rec.loki_analysis_id = new_loki_aid
                            await session.commit()
                    loki_resp = await self.client.create_job_upload(
                        analysis_id=new_loki_aid,
                        target_person_ids=target_person_ids,
                        ref_images=ref_images,
                        preset=preset,
                        short_edge=short_edge,
                        seed=seed,
                        webhook_url=webhook_url,
                        external_job_id=job_id,
                        use_cache=use_cache,
                    )
                else:
                    raise
        except Exception as exc:
            err_msg = str(exc)[:500]
            err_code = classify_remake_error_code(err_msg)
            async with self._session() as session:
                j = await session.get(RemakeJobRecord, job_id)
                if j is not None:
                    j.stage = "failed"
                    j.error = err_msg
                    j.error_code = err_code
                    j.updated_at = datetime.now()
                    await session.commit()
            raise

        submitted_at = datetime.now()
        submit_sec = round((submitted_at - clicked_at).total_seconds(), 2)
        async with self._session() as session:
            j = await session.get(RemakeJobRecord, job_id)
            assert j is not None
            j.loki_job_id = str(loki_resp.get("job_id") or "")
            j.preset_resolved = str(loki_resp.get("preset") or preset)
            j.stage = str(loki_resp.get("stage") or "queued")
            j.deduplicated = bool(loki_resp.get("deduplicated", False))
            j.submitted_at = submitted_at
            j.submit_sec = submit_sec
            j.message = "В очереди LOKI Remake"
            j.updated_at = submitted_at
            await session.commit()
            users_by_id: dict[str, UserRecord] = {}
            if j.owner_user_id:
                u = await session.get(UserRecord, j.owner_user_id)
                if u:
                    users_by_id[u.id] = u
            return self._serialize_job(j, users_by_id, frontend_base)

    async def start_partner_job_upload(
        self,
        *,
        key: RemakeApiKeyRecord,
        ref_files: list[tuple[str, bytes]],
        video_bytes: bytes | None = None,
        video_filename: str = "clip.mp4",
        analysis_id: str | None = None,
        target_person_ids: list[str] | None = None,
        title: str | None = None,
        preset: str = "auto",
        short_edge: int = 736,
        seed: int | None = None,
        webhook_url: str | None = None,
        external_job_id: str | None = None,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        if not ref_files or len(ref_files) > MAX_PEOPLE:
            raise RemakeError(
                "Загрузите от 1 до 3 портретных фото (ref_images)",
                error_code="too_many_refs",
            )

        clean_ext = (external_job_id or "").strip()[:128] or None
        if clean_ext:
            async with self._session() as session:
                existing = await session.scalar(
                    select(RemakeJobRecord).where(
                        RemakeJobRecord.api_key_id == key.id,
                        RemakeJobRecord.external_job_id == clean_ext,
                    )
                )
                if existing is not None:
                    return self.serialize_partner_job(existing, deduplicated=True)

        resolved_aid = (analysis_id or "").strip() or None
        if resolved_aid:
            ana = await self.get_partner_analysis(resolved_aid, api_key_id=key.id)
        elif video_bytes:
            ana = await self.analyze_video(
                owner_user_id=None,
                video_bytes=video_bytes,
                filename=video_filename,
                title=title,
                max_people=MAX_PEOPLE,
                api_key_id=key.id,
                client_name=key.company_name,
            )
            resolved_aid = ana["id"]
        else:
            raise RemakeError("Передайте video или analysis_id")

        detected_people = ana.get("people") or []
        if target_person_ids:
            pids = [p.strip() for p in target_person_ids if p.strip()]
        else:
            if not detected_people:
                raise RemakeError("В видео не найдено лиц для замены", error_code="person_not_found")
            if len(ref_files) == 1:
                pids = [str(detected_people[0]["person_id"])]
            else:
                if len(detected_people) < len(ref_files):
                    raise RemakeError(
                        "В видео найдено меньше персонажей, чем загружено портретов; укажите target_person_ids",
                        error_code="too_many_refs",
                    )
                pids = [str(detected_people[i]["person_id"]) for i in range(len(ref_files))]

        if len(pids) != len(ref_files):
            raise RemakeError(
                "Количество target_person_ids должно совпадать с количеством фото",
                error_code="too_many_refs",
            )

        targets: list[dict[str, str]] = []
        for idx, (fname, blob) in enumerate(ref_files):
            low = (fname or "ref.jpg").strip().lower()
            ext = next((e for e in (".jpg", ".jpeg", ".png", ".webp") if low.endswith(e)), ".jpg")
            if not blob:
                raise RemakeError("Файл референсного фото пустой")
            rkey = f"remake/refs/key_{key.id}/{uuid.uuid4().hex[:16]}{ext}"
            await self._objects.put(blob, rkey, f"ref{ext}")
            targets.append({"person_id": pids[idx], "ref_image_key": rkey})

        effective_wh = (webhook_url or "").strip() or key.webhook_url
        created = await self.start_job(
            owner_user_id=None,
            analysis_id=resolved_aid,
            targets=targets,
            title=title,
            preset=preset,
            short_edge=short_edge,
            seed=seed,
            use_cache=use_cache,
            api_key_id=key.id,
            client_name=key.company_name,
            external_job_id=clean_ext,
            client_webhook_url=effective_wh,
        )
        async with self._session() as session:
            rec = await session.get(RemakeJobRecord, created["id"])
            assert rec is not None
            return self.serialize_partner_job(rec)

    async def get_partner_job(self, job_id: str, *, api_key_id: str) -> dict[str, Any]:
        async with self._session() as session:
            job = await session.get(RemakeJobRecord, job_id)
            if job is None or job.api_key_id != api_key_id:
                raise RemakeNotFoundError(job_id)
            return self.serialize_partner_job(job)

    async def get_partner_result_bytes(self, job_id: str, *, api_key_id: str) -> bytes:
        async with self._session() as session:
            job = await session.get(RemakeJobRecord, job_id)
            if job is None or job.api_key_id != api_key_id:
                raise RemakeNotFoundError(job_id)
            if job.stage != "done" or not job.result_r2_key:
                raise RemakeError(f"Видео ещё не готово (stage={job.stage})")
            r2_key = job.result_r2_key
        return await self._objects.get_bytes(r2_key)

    # ------------------------------------------------------------------
    # Step 3 & 4: Webhook, Polling & Archiving result.mp4 to R2
    # ------------------------------------------------------------------

    async def handle_webhook(self, raw_body: bytes, signature: str | None) -> dict[str, Any]:
        if not self.client.webhook_enabled:
            raise LokiNotConfiguredError("LOKI_WEBHOOK_SECRET не настроен на сервере")
        if not self.client.verify_webhook(raw_body, signature):
            raise PermissionError("Неверная HMAC-подпись вебхука")
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            raise RemakeError("Некорректный JSON вебхука") from exc

        ext_id = str(payload.get("external_job_id") or "").strip()
        loki_id = str(payload.get("job_id") or "").strip()
        async with self._session() as session:
            job: RemakeJobRecord | None = None
            if ext_id:
                job = await session.get(RemakeJobRecord, ext_id)
            if job is None and loki_id:
                job = await session.scalar(select(RemakeJobRecord).where(RemakeJobRecord.loki_job_id == loki_id))
            if job is None:
                logger.warning(f"[remake] webhook for unknown job ext={ext_id} loki={loki_id}")
                return {"ok": True, "matched": False}
            job_id = job.id

        await self._apply_loki_status(job_id, payload)
        return {"ok": True, "matched": True, "job_id": job_id}

    async def _apply_loki_status(self, job_id: str, data: dict[str, Any]) -> None:
        now = datetime.now()
        incoming_stage = str(data.get("stage") or "").strip().lower()
        should_download = False
        should_notify_partner = False

        async with self._session() as session:
            job = await session.get(RemakeJobRecord, job_id)
            if job is None:
                return
            if job.stage == "done" and job.result_r2_key and job.cost_finalized:
                return

            if data.get("est_cost_usd") is not None:
                job.est_cost_usd = round(float(data["est_cost_usd"]), 4)
            if data.get("gpu_active_sec") is not None:
                job.gpu_active_sec = round(float(data["gpu_active_sec"]), 2)
            if data.get("gpu_boot_sec") is not None:
                job.gpu_boot_sec = round(float(data["gpu_boot_sec"]), 2)
            if data.get("gpu_idle_sec") is not None:
                job.gpu_idle_sec = round(float(data["gpu_idle_sec"]), 2)
            if isinstance(data.get("cost_breakdown"), dict):
                job.cost_breakdown_json = json.dumps(data["cost_breakdown"], ensure_ascii=False)
            if data.get("cost_finalized") is True or data.get("cache_hit") is True:
                job.cost_finalized = True

            if job.stage == "done" and job.result_r2_key:
                job.updated_at = now
                await session.commit()
                return

            if data.get("preset"):
                job.preset_resolved = str(data["preset"])
            if data.get("step") is not None:
                job.step = int(data["step"])
            if data.get("total_steps") is not None:
                job.total_steps = int(data["total_steps"])
            if data.get("message"):
                job.message = str(data["message"])[:300]
            if data.get("gpu_name"):
                job.gpu_name = str(data["gpu_name"])[:64]
            if data.get("elapsed_sec") is not None:
                job.loki_elapsed_sec = round(float(data["elapsed_sec"]), 2)
            if data.get("output_mb") is not None:
                job.output_mb = round(float(data["output_mb"]), 2)
            if data.get("cache_hit") is not None:
                job.cache_hit = bool(data["cache_hit"])

            if incoming_stage == "failed":
                job.stage = "failed"
                job.error = str(data.get("error") or data.get("message") or "Ошибка рендера")[:500]
                job.error_code = classify_remake_error_code(job.error)
                job.ready_at = now
                job.total_e2e_sec = round((now - job.clicked_at).total_seconds(), 2)
                if job.client_webhook_url:
                    should_notify_partner = True
            elif incoming_stage == "done":
                if job.render_done_at is None:
                    job.render_done_at = now
                if not job.result_r2_key:
                    job.stage = "downloading"
                    job.message = "Сохранение готового видео в хранилище..."
                    should_download = True
            elif incoming_stage in ("queued", "preprocessing", "prompting", "rendering"):
                if job.stage != "downloading":
                    job.stage = incoming_stage

            job.updated_at = now
            await session.commit()

        if should_download and job_id not in self._downloading_ids:
            self._spawn(self._finalize_download(job_id))
        elif should_notify_partner:
            self._spawn(self._notify_partner_webhook(job_id))

    async def _notify_partner_webhook(self, job_id: str) -> None:
        async with self._session() as session:
            job = await session.get(RemakeJobRecord, job_id)
            if job is None or not job.client_webhook_url:
                return
            wh_url = job.client_webhook_url
            wh_secret = ""
            if job.api_key_id:
                key_rec = await session.get(RemakeApiKeyRecord, job.api_key_id)
                if key_rec and key_rec.webhook_secret:
                    wh_secret = key_rec.webhook_secret
            payload = {
                "event": "remake.completed" if job.stage == "done" else "remake.failed",
                "job_id": job.id,
                "external_job_id": job.external_job_id,
                "stage": job.stage,
                "preset": job.preset_resolved or job.preset_requested,
                "duration_sec": job.duration_sec,
                "output_mb": job.output_mb,
                "elapsed_sec": job.total_e2e_sec,
                "result_url": f"/api/v1/remake/jobs/{job.id}/result.mp4" if job.stage == "done" else None,
                "error": job.error,
                "error_code": (
                    (job.error_code or classify_remake_error_code(job.error))
                    if job.stage == "failed"
                    else None
                ),
            }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if wh_secret:
            sig = "sha256=" + hmac.new(wh_secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
            headers["X-Remake-Signature"] = sig
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                await client.post(wh_url, content=body, headers=headers)
        except Exception as exc:
            logger.warning(f"[remake] partner webhook failed for {job_id}: {exc}")

    async def _finalize_download(self, job_id: str) -> None:
        if job_id in self._downloading_ids:
            return
        self._downloading_ids.add(job_id)
        t0 = time.monotonic()
        should_notify_partner = False
        try:
            async with self._session() as session:
                job = await session.get(RemakeJobRecord, job_id)
                if job is None or not job.loki_job_id or job.result_r2_key:
                    return
                loki_job_id = job.loki_job_id

            video_bytes = await self.client.download_result(loki_job_id)
            r2_key = f"remake/results/{job_id}.mp4"
            await self._objects.put(video_bytes, r2_key, f"remake_{job_id[:8]}.mp4")
            dl_sec = round(time.monotonic() - t0, 2)
            ready_at = datetime.now()

            async with self._session() as session:
                job = await session.get(RemakeJobRecord, job_id)
                if job is None:
                    return
                job.result_r2_key = r2_key
                job.output_mb = round(len(video_bytes) / (1024 * 1024), 2)
                job.download_r2_sec = dl_sec
                job.ready_at = ready_at
                job.total_e2e_sec = round((ready_at - job.clicked_at).total_seconds(), 2)
                job.stage = "done"
                job.message = "Готово"
                job.updated_at = ready_at
                should_notify_partner = bool(job.client_webhook_url)
                await session.commit()
                logger.info(
                    f"[remake] job {job_id} ready: e2e={job.total_e2e_sec}s "
                    f"(loki={job.loki_elapsed_sec}s, dl={dl_sec}s, cost=${job.est_cost_usd}, cache={job.cache_hit})"
                )
        except Exception as exc:
            logger.error(f"[remake] failed to archive result for {job_id}: {exc}")
            async with self._session() as session:
                job = await session.get(RemakeJobRecord, job_id)
                if job is not None and not job.result_r2_key:
                    job.stage = "failed"
                    job.error = f"Не удалось сохранить видео из LOKI: {exc}"[:500]
                    job.error_code = classify_remake_error_code(job.error)
                    job.updated_at = datetime.now()
                    should_notify_partner = bool(job.client_webhook_url)
                    await session.commit()
        finally:
            self._downloading_ids.discard(job_id)
        if should_notify_partner:
            self._spawn(self._notify_partner_webhook(job_id))

    async def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await self.poll_active_jobs_once()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.warning(f"[remake] poller tick error: {e}")
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=POLL_INTERVAL_SEC)
            except asyncio.TimeoutError:
                continue

    async def poll_active_jobs_once(self) -> None:
        if not self.client.enabled:
            return
        async with self._session() as session:
            active = list(
                await session.scalars(
                    select(RemakeJobRecord)
                    .where(RemakeJobRecord.stage.in_(ACTIVE_STAGES), RemakeJobRecord.loki_job_id.is_not(None))
                    .order_by(RemakeJobRecord.created_at.desc())
                    .limit(20)
                )
            )
        for job in active:
            if job.id in self._downloading_ids:
                continue
            if job.stage == "downloading" and not job.result_r2_key:
                self._spawn(self._finalize_download(job.id))
                continue
            if not job.loki_job_id:
                continue
            try:
                status = await self.client.get_job(job.loki_job_id)
                await self._apply_loki_status(job.id, status)
            except Exception as e:
                logger.warning(f"[remake] poll job {job.id} failed: {e}")

        # Reconcile teardown scaledown_window=60 tail cost on recently finished jobs
        now = datetime.now()
        min_cutoff = now - timedelta(seconds=COST_RECONCILE_MIN_AGE_SEC)
        async with self._session() as session:
            pending_cost = list(
                await session.scalars(
                    select(RemakeJobRecord)
                    .where(
                        RemakeJobRecord.stage == "done",
                        RemakeJobRecord.loki_job_id.is_not(None),
                        RemakeJobRecord.cache_hit.is_(False),
                        RemakeJobRecord.render_done_at.is_not(None),
                        RemakeJobRecord.render_done_at <= min_cutoff,
                        (RemakeJobRecord.cost_finalized.is_(False)) | (RemakeJobRecord.cost_finalized.is_(None)),
                    )
                    .order_by(RemakeJobRecord.render_done_at.desc())
                    .limit(10)
                )
            )
        for job in pending_cost:
            if not job.loki_job_id:
                continue
            try:
                status = await self.client.get_job(job.loki_job_id)
                await self._apply_loki_status(job.id, status)
                age_sec = (now - job.render_done_at).total_seconds() if job.render_done_at else 0.0
                if not status.get("cost_finalized") and age_sec >= COST_RECONCILE_MAX_AGE_SEC:
                    async with self._session() as session:
                        rec = await session.get(RemakeJobRecord, job.id)
                        if rec is not None and not rec.cost_finalized:
                            rec.cost_finalized = True
                            await session.commit()
            except Exception as e:
                logger.warning(f"[remake] cost reconcile job {job.id} failed: {e}")

    # ------------------------------------------------------------------
    # Jobs list, delete, share, public view & detailed analytics
    # ------------------------------------------------------------------

    async def list_jobs(self, *, limit: int = 50, frontend_base: str = "") -> list[dict[str, Any]]:
        async with self._session() as session:
            rows = list(
                await session.scalars(select(RemakeJobRecord).order_by(RemakeJobRecord.created_at.desc()).limit(limit))
            )
            u_ids = {r.owner_user_id for r in rows if r.owner_user_id}
            a_ids = {r.analysis_id for r in rows if r.analysis_id}
            users = (
                {u.id: u for u in await session.scalars(select(UserRecord).where(UserRecord.id.in_(u_ids)))}
                if u_ids
                else {}
            )
            analyses = (
                {a.id: a for a in await session.scalars(select(RemakeAnalysisRecord).where(RemakeAnalysisRecord.id.in_(a_ids)))}
                if a_ids
                else {}
            )
            return [self._serialize_job(r, users, frontend_base, analyses) for r in rows]

    async def get_job(self, job_id: str, *, frontend_base: str = "") -> dict[str, Any]:
        async with self._session() as session:
            job = await session.get(RemakeJobRecord, job_id)
            if job is None:
                raise RemakeNotFoundError(job_id)
            users: dict[str, UserRecord] = {}
            if job.owner_user_id:
                u = await session.get(UserRecord, job.owner_user_id)
                if u:
                    users[u.id] = u
            analyses: dict[str, RemakeAnalysisRecord] = {}
            if job.analysis_id:
                a = await session.get(RemakeAnalysisRecord, job.analysis_id)
                if a:
                    analyses[a.id] = a
            return self._serialize_job(job, users, frontend_base, analyses)

    async def update_job_qa(
        self,
        job_id: str,
        *,
        qa_rating: int | None,
        qa_note: str | None = None,
    ) -> dict[str, Any]:
        if qa_rating not in (None, -1, 1):
            raise RemakeError("qa_rating должен быть 1, -1 или null")
        async with self._session() as session:
            job = await session.get(RemakeJobRecord, job_id)
            if job is None:
                raise RemakeNotFoundError(job_id)
            job.qa_rating = qa_rating
            if qa_note is not None:
                job.qa_note = qa_note.strip()[:500] or None
            job.updated_at = datetime.now()
            await session.commit()
        return await self.get_job(job_id)

    async def delete_job(self, job_id: str) -> None:
        async with self._session() as session:
            job = await session.get(RemakeJobRecord, job_id)
            if job is None:
                raise RemakeNotFoundError(job_id)
            await session.delete(job)
            await session.commit()

    async def set_share(self, job_id: str, is_shared: bool, *, frontend_base: str = "") -> dict[str, Any]:
        async with self._session() as session:
            job = await session.get(RemakeJobRecord, job_id)
            if job is None:
                raise RemakeNotFoundError(job_id)
            if is_shared and (job.stage != "done" or not job.result_r2_key):
                raise RemakeError("Поделиться можно только готовым видео")
            job.is_shared = bool(is_shared)
            job.updated_at = datetime.now()
            await session.commit()
            return self._serialize_job(job, None, frontend_base)

    async def get_public_share(self, slug: str, referrals=None) -> dict[str, Any]:
        clean_slug = slug.strip()
        async with self._session() as session:
            job = await session.scalar(
                select(RemakeJobRecord).where(
                    RemakeJobRecord.share_slug == clean_slug,
                    RemakeJobRecord.is_shared.is_(True),
                    RemakeJobRecord.stage == "done",
                )
            )
            if job is None or not job.result_r2_key:
                raise RemakeNotFoundError(clean_slug)
            tpl_slug: str | None = None
            if job.template_id:
                tpl = await session.get(RemakeTemplateRecord, job.template_id)
                if tpl:
                    tpl_slug = tpl.slug
            owner_id = job.owner_user_id
            video_url = self._objects.url(job.result_r2_key)
            title = job.title or "Вирусный ремейк"
            duration_sec = job.duration_sec
            created_at = job.created_at

        ref_code: str | None = None
        if owner_id and referrals is not None:
            try:
                link = await referrals.get_or_create_personal_link(owner_id)
                ref_code = link.code
            except Exception:
                ref_code = None

        return {
            "share_slug": clean_slug,
            "title": title,
            "video_url": video_url,
            "duration_sec": duration_sec,
            "template_slug": tpl_slug,
            "author_ref_code": ref_code,
            "created_at": created_at,
        }

    async def analytics_summary(
        self,
        *,
        days: int = 30,
        api_key_id: str | None = None,
        frontend_base: str = "",
    ) -> dict[str, Any]:
        cutoff = datetime.now() - timedelta(days=max(1, min(days, 365)))
        async with self._session() as session:
            all_rows = list(
                await session.scalars(
                    select(RemakeJobRecord)
                    .where(RemakeJobRecord.created_at >= cutoff)
                    .order_by(RemakeJobRecord.created_at.desc())
                )
            )
            u_ids = {r.owner_user_id for r in all_rows if r.owner_user_id}
            a_ids = {r.analysis_id for r in all_rows if r.analysis_id}
            users = (
                {u.id: u for u in await session.scalars(select(UserRecord).where(UserRecord.id.in_(u_ids)))}
                if u_ids
                else {}
            )
            analyses = (
                {a.id: a for a in await session.scalars(select(RemakeAnalysisRecord).where(RemakeAnalysisRecord.id.in_(a_ids)))}
                if a_ids
                else {}
            )

        by_client_map: dict[str, dict[str, Any]] = {}
        for r in all_rows:
            cid = r.api_key_id or "__admin__"
            owner = users.get(r.owner_user_id) if r.owner_user_id else None
            cname = r.client_name or (display_username(owner) if owner else None) or "Админка"
            cb = by_client_map.setdefault(
                cid,
                {
                    "api_key_id": r.api_key_id,
                    "client_name": cname,
                    "count": 0,
                    "done": 0,
                    "failed": 0,
                    "cost_usd": 0.0,
                    "cost_n": 0,
                    "e2e_sum": 0.0,
                    "e2e_n": 0,
                },
            )
            cb["count"] += 1
            if r.stage == "done":
                cb["done"] += 1
            elif r.stage == "failed":
                cb["failed"] += 1
            if r.est_cost_usd is not None:
                cb["cost_usd"] += float(r.est_cost_usd)
                cb["cost_n"] += 1
            if r.stage == "done" and r.total_e2e_sec is not None:
                cb["e2e_sum"] += float(r.total_e2e_sec)
                cb["e2e_n"] += 1

        by_client = [
            {
                "api_key_id": b["api_key_id"],
                "client_name": b["client_name"],
                "count": b["count"],
                "done": b["done"],
                "failed": b["failed"],
                "cost_usd": round(b["cost_usd"], 4),
                "avg_cost_usd": round(b["cost_usd"] / b["cost_n"], 4) if b["cost_n"] else 0.0,
                "avg_e2e_sec": round(b["e2e_sum"] / b["e2e_n"], 2) if b["e2e_n"] else None,
            }
            for b in sorted(by_client_map.values(), key=lambda x: (-x["cost_usd"], -x["count"]))
        ]

        if api_key_id == "__admin__":
            rows = [r for r in all_rows if r.api_key_id is None]
        elif api_key_id:
            rows = [r for r in all_rows if r.api_key_id == api_key_id]
        else:
            rows = all_rows

        done_rows = [r for r in rows if r.stage == "done"]
        failed_rows = [r for r in rows if r.stage == "failed"]
        active_rows = [r for r in rows if r.stage in ACTIVE_STAGES]
        cache_hits = sum(1 for r in done_rows if r.cache_hit)

        costs = [float(r.est_cost_usd) for r in rows if r.est_cost_usd is not None]
        e2e_times = [float(r.total_e2e_sec) for r in done_rows if r.total_e2e_sec is not None]
        loki_times = [float(r.loki_elapsed_sec) for r in done_rows if r.loki_elapsed_sec is not None]
        gpu_active_times = [
            float(r.gpu_active_sec if r.gpu_active_sec is not None else r.loki_elapsed_sec)
            for r in done_rows
            if (r.gpu_active_sec is not None or r.loki_elapsed_sec is not None)
        ]
        dl_times = [float(r.download_r2_sec) for r in done_rows if r.download_r2_sec is not None]
        total_mb = round(sum(float(r.output_mb or 0.0) for r in done_rows), 2)

        by_preset_map: dict[str, dict[str, Any]] = {}
        for r in rows:
            key = r.preset_resolved or r.preset_requested or "auto"
            bucket = by_preset_map.setdefault(
                key, {"preset": key, "count": 0, "done": 0, "cost_usd": 0.0, "e2e_sum": 0.0, "e2e_n": 0}
            )
            bucket["count"] += 1
            if r.stage == "done":
                bucket["done"] += 1
            if r.est_cost_usd is not None:
                bucket["cost_usd"] = round(bucket["cost_usd"] + float(r.est_cost_usd), 4)
            if r.stage == "done" and r.total_e2e_sec is not None:
                bucket["e2e_sum"] += float(r.total_e2e_sec)
                bucket["e2e_n"] += 1

        by_preset = [
            {
                "preset": b["preset"],
                "count": b["count"],
                "done": b["done"],
                "cost_usd": round(b["cost_usd"], 4),
                "avg_e2e_sec": round(b["e2e_sum"] / b["e2e_n"], 2) if b["e2e_n"] else None,
            }
            for b in sorted(by_preset_map.values(), key=lambda x: -x["count"])
        ]

        return {
            "days": days,
            "configured": self.client.enabled,
            "webhook_configured": self.client.webhook_enabled,
            "totals": {
                "total_jobs": len(rows),
                "done_jobs": len(done_rows),
                "failed_jobs": len(failed_rows),
                "active_jobs": len(active_rows),
                "cache_hits": cache_hits,
                "cache_hit_rate_pct": round((cache_hits / len(done_rows)) * 100.0, 1) if done_rows else 0.0,
                "total_cost_usd": round(sum(costs), 4),
                "avg_cost_usd": round(sum(costs) / len(costs), 4) if costs else 0.0,
                "avg_e2e_sec": round(sum(e2e_times) / len(e2e_times), 2) if e2e_times else None,
                "p95_e2e_sec": _percentile(e2e_times, 0.95),
                "avg_loki_sec": round(sum(loki_times) / len(loki_times), 2) if loki_times else None,
                "avg_gpu_active_sec": round(sum(gpu_active_times) / len(gpu_active_times), 2)
                if gpu_active_times
                else None,
                "avg_download_sec": round(sum(dl_times) / len(dl_times), 2) if dl_times else None,
                "total_output_mb": total_mb,
            },
            "by_preset": by_preset,
            "by_client": by_client,
            "jobs": [self._serialize_job(r, users, frontend_base, analyses) for r in rows[:100]],
        }
