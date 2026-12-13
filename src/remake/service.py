"""LOKI Remake domain service: analyses, reusable templates, async jobs, R2 archival, and cost/timing analytics."""

from __future__ import annotations

import asyncio
import json
import mimetypes
import re
import secrets
import time
import uuid
from datetime import datetime, timedelta
from typing import Any

from loguru import logger
from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text, select
from sqlalchemy.orm import Mapped, mapped_column

from src.auth.service import UserRecord, display_username
from src.core.db import Base, Database
from src.core.settings import Settings
from src.remake.client import LokiApiError, LokiClient, LokiNotConfiguredError
from src.storage.objects import ObjectStore

MAX_VIDEO_BYTES = 80 * 1024 * 1024  # 80 MB (safe under Cloudflare 100 MB limit)
ALLOWED_VIDEO_EXTS = {".mp4", ".mov", ".webm", ".m4v"}
ALLOWED_PRESETS = {"auto", "fusion_4st", "v11_8st"}
ALLOWED_SHORT_EDGES = {480, 736}
ACTIVE_STAGES = ("queued", "preprocessing", "prompting", "rendering", "downloading")
POLL_INTERVAL_SEC = 8.0
_SLUG_RE = re.compile(r"[^a-z0-9-]+")


class RemakeError(ValueError):
    """Domain validation error in LOKI Remake operations."""


class RemakeNotFoundError(LookupError):
    """Requested analysis, template, or job does not exist."""


class RemakeAnalysisRecord(Base):
    __tablename__ = "remake_analyses"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    loki_analysis_id: Mapped[str] = mapped_column(String(64), index=True)
    owner_user_id: Mapped[str | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), index=True, default=None
    )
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

    deduplicated: Mapped[bool] = mapped_column(Boolean, default=False)
    cache_hit: Mapped[bool] = mapped_column(Boolean, default=False)
    gpu_name: Mapped[str | None] = mapped_column(String(64), default=None)

    est_cost_usd: Mapped[float | None] = mapped_column(Float, default=None)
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
        return out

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
    ) -> dict[str, Any]:
        owner = users_by_id.get(job.owner_user_id) if (users_by_id and job.owner_user_id) else None
        try:
            targets = json.loads(job.targets_json or "[]")
        except Exception:
            targets = []
        result_url = self._objects.url(job.result_r2_key) if job.result_r2_key else None
        download_name = f"remake_{job.id[:8]}.mp4"
        download_url = self._objects.url(job.result_r2_key, download_name=download_name) if job.result_r2_key else None
        share_url = f"{frontend_base.rstrip('/')}/r/{job.share_slug}" if (job.is_shared and frontend_base) else None
        return {
            "id": job.id,
            "loki_job_id": job.loki_job_id,
            "analysis_id": job.analysis_id,
            "template_id": job.template_id,
            "owner_user_id": job.owner_user_id,
            "owner_username": display_username(owner) if owner else None,
            "title": job.title or f"Ремейк {job.id[:6]}",
            "preset_requested": job.preset_requested,
            "preset_resolved": job.preset_resolved,
            "short_edge": job.short_edge,
            "seed": job.seed,
            "use_cache": bool(job.use_cache),
            "targets_count": int(job.targets_count or 0),
            "targets": targets,
            "stage": job.stage,
            "step": job.step,
            "total_steps": job.total_steps,
            "message": job.message,
            "error": job.error,
            "deduplicated": bool(job.deduplicated),
            "cache_hit": bool(job.cache_hit),
            "gpu_name": job.gpu_name,
            "est_cost_usd": job.est_cost_usd,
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
        max_people: int = 8,
    ) -> dict[str, Any]:
        if not video_bytes:
            raise RemakeError("Файл видео пустой")
        if len(video_bytes) > MAX_VIDEO_BYTES:
            raise RemakeError(f"Видео слишком большое (максимум {MAX_VIDEO_BYTES // (1024 * 1024)} МБ)")
        ext = _safe_ext(filename)
        if not ext:
            raise RemakeError("Поддерживаются только видеофайлы .mp4, .mov, .webm, .m4v")

        local_id = uuid.uuid4().hex[:16]
        source_r2_key = f"remake/sources/{local_id}{ext}"
        t0 = time.monotonic()

        # Store source in R2 so templates and re-analysis never depend on Modal's 24h TTL
        await self._objects.put(video_bytes, source_r2_key, f"{local_id}{ext}")

        loki_resp = await self.client.analyze_upload(video_bytes, filename or f"{local_id}{ext}", max_people=max_people)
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

        analyze_sec = round(time.monotonic() - t0, 2)
        clean_title = (title or "").strip()[:160] or (filename or "clip.mp4").rsplit(".", 1)[0][:160]
        rec = RemakeAnalysisRecord(
            id=local_id,
            loki_analysis_id=loki_analysis_id,
            owner_user_id=owner_user_id,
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
    ) -> dict[str, Any]:
        clicked_at = datetime.now()
        if not targets or len(targets) > 5:
            raise RemakeError("Нужно выбрать от 1 до 5 персонажей для замены")
        if preset not in ALLOWED_PRESETS:
            raise RemakeError("Недопустимый пресет (auto, fusion_4st, v11_8st)")
        if short_edge not in ALLOWED_SHORT_EDGES:
            raise RemakeError("Разрешение short_edge должно быть 480 или 736")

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
                    re_resp = await self.client.analyze_upload(src_bytes, source_filename, max_people=8)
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
            async with self._session() as session:
                j = await session.get(RemakeJobRecord, job_id)
                if j is not None:
                    j.stage = "failed"
                    j.error = str(exc)[:500]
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

        async with self._session() as session:
            job = await session.get(RemakeJobRecord, job_id)
            if job is None:
                return
            if job.stage == "done" and job.result_r2_key:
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
            if data.get("est_cost_usd") is not None:
                job.est_cost_usd = round(float(data["est_cost_usd"]), 4)
            if data.get("output_mb") is not None:
                job.output_mb = round(float(data["output_mb"]), 2)
            if data.get("cache_hit") is not None:
                job.cache_hit = bool(data["cache_hit"])

            if incoming_stage == "failed":
                job.stage = "failed"
                job.error = str(data.get("error") or data.get("message") or "Ошибка рендера на LOKI")[:500]
                job.ready_at = now
                job.total_e2e_sec = round((now - job.clicked_at).total_seconds(), 2)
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

    async def _finalize_download(self, job_id: str) -> None:
        if job_id in self._downloading_ids:
            return
        self._downloading_ids.add(job_id)
        t0 = time.monotonic()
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
                    job.updated_at = datetime.now()
                    await session.commit()
        finally:
            self._downloading_ids.discard(job_id)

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

    # ------------------------------------------------------------------
    # Jobs list, delete, share, public view & detailed analytics
    # ------------------------------------------------------------------

    async def list_jobs(self, *, limit: int = 50, frontend_base: str = "") -> list[dict[str, Any]]:
        async with self._session() as session:
            rows = list(
                await session.scalars(select(RemakeJobRecord).order_by(RemakeJobRecord.created_at.desc()).limit(limit))
            )
            u_ids = {r.owner_user_id for r in rows if r.owner_user_id}
            users = (
                {u.id: u for u in await session.scalars(select(UserRecord).where(UserRecord.id.in_(u_ids)))}
                if u_ids
                else {}
            )
            return [self._serialize_job(r, users, frontend_base) for r in rows]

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
            return self._serialize_job(job, users, frontend_base)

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

    async def analytics_summary(self, *, days: int = 30, frontend_base: str = "") -> dict[str, Any]:
        cutoff = datetime.now() - timedelta(days=max(1, min(days, 365)))
        async with self._session() as session:
            rows = list(
                await session.scalars(
                    select(RemakeJobRecord)
                    .where(RemakeJobRecord.created_at >= cutoff)
                    .order_by(RemakeJobRecord.created_at.desc())
                )
            )
            u_ids = {r.owner_user_id for r in rows if r.owner_user_id}
            users = (
                {u.id: u for u in await session.scalars(select(UserRecord).where(UserRecord.id.in_(u_ids)))}
                if u_ids
                else {}
            )

        done_rows = [r for r in rows if r.stage == "done"]
        failed_rows = [r for r in rows if r.stage == "failed"]
        active_rows = [r for r in rows if r.stage in ACTIVE_STAGES]
        cache_hits = sum(1 for r in done_rows if r.cache_hit)

        costs = [float(r.est_cost_usd) for r in rows if r.est_cost_usd is not None]
        e2e_times = [float(r.total_e2e_sec) for r in done_rows if r.total_e2e_sec is not None]
        loki_times = [float(r.loki_elapsed_sec) for r in done_rows if r.loki_elapsed_sec is not None]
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
                "avg_download_sec": round(sum(dl_times) / len(dl_times), 2) if dl_times else None,
                "total_output_mb": total_mb,
            },
            "by_preset": by_preset,
            "jobs": [self._serialize_job(r, users, frontend_base) for r in rows[:100]],
        }
