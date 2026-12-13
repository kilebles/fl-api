"""LOKI Remake FastAPI routes: admin-only workspace endpoints + HMAC webhook + public share page."""

from __future__ import annotations

import uuid
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from pydantic import BaseModel, Field

from src.api.auth import AdminCaller, _frontend_base, get_settings_dep
from src.core.settings import Settings
from src.remake.client import LokiApiError, LokiNotConfiguredError
from src.remake.service import RemakeError, RemakeNotFoundError, RemakeService

remake_router = APIRouter(prefix="/api/remake", tags=["remake"])
remake_public_router = APIRouter(tags=["remake-public"])

MAX_REF_IMAGE_BYTES = 15 * 1024 * 1024
ALLOWED_IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def get_remake(request: Request) -> RemakeService:
    return request.app.state.remake


Remake = Annotated[RemakeService, Depends(get_remake)]


class RemakeTargetIn(BaseModel):
    person_id: str = Field(min_length=1, max_length=64)
    ref_image_key: str = Field(min_length=1, max_length=300)


class RemakeTemplateCreateIn(BaseModel):
    analysis_id: str = Field(min_length=1, max_length=64)
    title: str = Field(min_length=1, max_length=160)
    category: str = Field(default="Вирусные", max_length=64)
    is_public: bool = True


class RemakeTemplatePatchIn(BaseModel):
    title: str | None = Field(default=None, max_length=160)
    category: str | None = Field(default=None, max_length=64)
    preview_job_id: str | None = Field(default=None, max_length=64)
    clear_preview: bool = False


class RemakeJobCreateIn(BaseModel):
    analysis_id: str = Field(min_length=1, max_length=64)
    template_id: str | None = Field(default=None, max_length=64)
    title: str | None = Field(default=None, max_length=160)
    targets: list[RemakeTargetIn] = Field(min_length=1, max_length=5)
    preset: Literal["auto", "fusion_4st", "v11_8st"] = "auto"
    short_edge: Literal[480, 736] = 736
    seed: int | None = Field(default=None, ge=0, le=2_147_483_647)
    use_cache: bool = True


class RemakeShareIn(BaseModel):
    is_shared: bool = True


@remake_router.get("/health")
async def remake_health(_admin: AdminCaller, remake: Remake) -> dict[str, Any]:
    if not remake.client.enabled:
        return {"configured": False, "webhook_configured": remake.client.webhook_enabled, "upstream": None}
    try:
        upstream = await remake.client.health()
        return {"configured": True, "webhook_configured": remake.client.webhook_enabled, "upstream": upstream}
    except Exception as exc:
        return {
            "configured": True,
            "webhook_configured": remake.client.webhook_enabled,
            "upstream": None,
            "error": str(exc)[:200],
        }


@remake_router.post("/ref-image", status_code=201)
async def upload_ref_image(
    admin: AdminCaller,
    request: Request,
    file: UploadFile = File(...),
) -> dict[str, str]:
    filename = (file.filename or "ref.jpg").strip().lower()
    ext = next((e for e in ALLOWED_IMG_EXTS if filename.endswith(e)), "")
    if not ext:
        raise HTTPException(422, "Поддерживаются только изображения .jpg, .jpeg, .png, .webp")
    data = await file.read(MAX_REF_IMAGE_BYTES + 1)
    if not data:
        raise HTTPException(422, "Файл пустой")
    if len(data) > MAX_REF_IMAGE_BYTES:
        raise HTTPException(413, "Изображение слишком большое (максимум 15 МБ)")
    uid = admin.user_id or "service"
    key = f"remake/refs/{uid}/{uuid.uuid4().hex[:16]}{ext}"
    await request.app.state.objects.put(data, key, f"ref{ext}")
    return {"key": key, "url": request.app.state.objects.url(key)}


@remake_router.post("/analyses/upload", status_code=201)
async def analyze_video_upload(
    admin: AdminCaller,
    remake: Remake,
    video: UploadFile = File(...),
    title: str = Form(default=""),
    max_people: int = Form(default=8),
) -> dict[str, Any]:
    data = await video.read()
    try:
        return await remake.analyze_video(
            owner_user_id=admin.user_id,
            video_bytes=data,
            filename=video.filename or "clip.mp4",
            title=title or None,
            max_people=max_people,
        )
    except LokiNotConfiguredError as exc:
        raise HTTPException(503, str(exc)) from None
    except LokiApiError as exc:
        raise HTTPException(502, f"Ошибка LOKI API ({exc.status_code}): {exc.detail}") from None


@remake_router.get("/analyses/{analysis_id}")
async def get_analysis(analysis_id: str, _admin: AdminCaller, remake: Remake) -> dict[str, Any]:
    return await remake.get_analysis(analysis_id)


@remake_router.get("/templates")
async def list_templates(_admin: AdminCaller, remake: Remake) -> list[dict[str, Any]]:
    return await remake.list_templates()


@remake_router.post("/templates", status_code=201)
async def create_template(body: RemakeTemplateCreateIn, admin: AdminCaller, remake: Remake) -> dict[str, Any]:
    return await remake.create_template(
        owner_user_id=admin.user_id,
        analysis_id=body.analysis_id,
        title=body.title,
        category=body.category,
        is_public=body.is_public,
    )


@remake_router.patch("/templates/{template_id}")
async def update_template(
    template_id: str,
    body: RemakeTemplatePatchIn,
    _admin: AdminCaller,
    remake: Remake,
) -> dict[str, Any]:
    return await remake.update_template(
        template_id,
        title=body.title,
        category=body.category,
        preview_job_id=body.preview_job_id,
        clear_preview=body.clear_preview,
    )


@remake_router.post("/templates/{template_id}/preview")
async def upload_template_preview(
    template_id: str,
    _admin: AdminCaller,
    remake: Remake,
    video: UploadFile = File(...),
) -> dict[str, Any]:
    data = await video.read()
    return await remake.upload_template_preview(
        template_id,
        video_bytes=data,
        filename=video.filename or "preview.mp4",
    )


@remake_router.delete("/templates/{template_id}", status_code=204)
async def delete_template(template_id: str, _admin: AdminCaller, remake: Remake) -> None:
    await remake.delete_template(template_id)


@remake_router.get("/jobs")
async def list_jobs(
    _admin: AdminCaller,
    request: Request,
    remake: Remake,
    settings: Annotated[Settings, Depends(get_settings_dep)],
    limit: int = Query(50, ge=1, le=200),
) -> list[dict[str, Any]]:
    return await remake.list_jobs(limit=limit, frontend_base=_frontend_base(request, settings))


@remake_router.post("/jobs", status_code=202)
async def create_job(
    body: RemakeJobCreateIn,
    admin: AdminCaller,
    request: Request,
    remake: Remake,
    settings: Annotated[Settings, Depends(get_settings_dep)],
) -> dict[str, Any]:
    try:
        return await remake.start_job(
            owner_user_id=admin.user_id,
            analysis_id=body.analysis_id,
            template_id=body.template_id,
            title=body.title,
            targets=[t.model_dump() for t in body.targets],
            preset=body.preset,
            short_edge=body.short_edge,
            seed=body.seed,
            use_cache=body.use_cache,
            frontend_base=_frontend_base(request, settings),
        )
    except LokiNotConfiguredError as exc:
        raise HTTPException(503, str(exc)) from None
    except LokiApiError as exc:
        raise HTTPException(502, f"Ошибка LOKI API ({exc.status_code}): {exc.detail}") from None


@remake_router.get("/jobs/{job_id}")
async def get_job(
    job_id: str,
    _admin: AdminCaller,
    request: Request,
    remake: Remake,
    settings: Annotated[Settings, Depends(get_settings_dep)],
) -> dict[str, Any]:
    return await remake.get_job(job_id, frontend_base=_frontend_base(request, settings))


@remake_router.delete("/jobs/{job_id}", status_code=204)
async def delete_job(job_id: str, _admin: AdminCaller, remake: Remake) -> None:
    await remake.delete_job(job_id)


@remake_router.post("/jobs/{job_id}/share")
async def share_job(
    job_id: str,
    body: RemakeShareIn,
    _admin: AdminCaller,
    request: Request,
    remake: Remake,
    settings: Annotated[Settings, Depends(get_settings_dep)],
) -> dict[str, Any]:
    return await remake.set_share(job_id, body.is_shared, frontend_base=_frontend_base(request, settings))


@remake_router.get("/analytics")
async def remake_analytics(
    _admin: AdminCaller,
    request: Request,
    remake: Remake,
    settings: Annotated[Settings, Depends(get_settings_dep)],
    days: int = Query(30, ge=1, le=365),
) -> dict[str, Any]:
    return await remake.analytics_summary(days=days, frontend_base=_frontend_base(request, settings))


# ---------------------------------------------------------------------------
# Public endpoints: HMAC-signed LOKI webhook + shared viral video viewer
# ---------------------------------------------------------------------------


@remake_public_router.post("/api/webhooks/loki")
async def loki_webhook(request: Request, remake: Remake) -> dict[str, Any]:
    raw_body = await request.body()
    sig = request.headers.get("x-loki-signature")
    try:
        return await remake.handle_webhook(raw_body, sig)
    except LokiNotConfiguredError as exc:
        raise HTTPException(503, str(exc)) from None
    except PermissionError as exc:
        raise HTTPException(401, str(exc)) from None
    except RemakeError as exc:
        raise HTTPException(422, str(exc)) from None


@remake_public_router.get("/api/remake/public/{slug}")
async def public_remake_share(slug: str, request: Request, remake: Remake) -> dict[str, Any]:
    try:
        return await remake.get_public_share(slug, referrals=getattr(request.app.state, "referrals", None))
    except RemakeNotFoundError:
        raise HTTPException(404, "Видео не найдено или доступ к нему закрыт") from None
