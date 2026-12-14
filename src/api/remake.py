"""LOKI Remake FastAPI routes: admin-only workspace endpoints + HMAC webhook + public share page."""

from __future__ import annotations

import uuid
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.openapi.utils import get_openapi
from fastapi.responses import HTMLResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from src.api.auth import AdminCaller, _frontend_base, get_settings_dep
from src.core.settings import Settings
from src.remake.client import LokiApiError, LokiNotConfiguredError
from src.remake.service import RemakeApiKeyRecord, RemakeError, RemakeNotFoundError, RemakeService

remake_router = APIRouter(prefix="/api/remake", tags=["remake"])
remake_public_router = APIRouter(tags=["remake-public"])
remake_partner_router = APIRouter(prefix="/api/v1/remake", tags=["remake-b2b"])

_PARTNER_BEARER = HTTPBearer(
    auto_error=False,
    description="Partner API key issued for your company (`rk_...`).",
)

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
    targets: list[RemakeTargetIn] = Field(min_length=1, max_length=3)
    preset: Literal["auto", "fusion_4st", "v11_8st"] = "auto"
    short_edge: Literal[480, 736] = 736
    seed: int | None = Field(default=None, ge=0, le=2_147_483_647)
    use_cache: bool = True


class RemakeShareIn(BaseModel):
    is_shared: bool = True


class RemakeApiKeyCreateIn(BaseModel):
    company_name: str = Field(min_length=1, max_length=120)
    webhook_url: str | None = Field(default=None, max_length=500)
    note: str = Field(default="", max_length=300)


class RemakeApiKeyPatchIn(BaseModel):
    company_name: str | None = Field(default=None, min_length=1, max_length=120)
    is_active: bool | None = None
    webhook_url: str | None = Field(default=None, max_length=500)
    note: str | None = Field(default=None, max_length=300)


class RemakeJobQaIn(BaseModel):
    qa_rating: Literal[-1, 1] | None = None
    qa_note: str | None = Field(default=None, max_length=500)


class PartnerDetectedPersonOut(BaseModel):
    person_id: str = Field(description="Identifier of the detected person (`person_1`..`person_3`).")
    label: str = Field(description="Human-readable label describing the person.")
    description_en: str = Field(description="English scene description.")
    appearances: int = Field(description="Number of sampled frames where the person appears.")
    screen_time_ratio: float = Field(description="Fraction of sampled frames with this person (0..1).")
    bbox: list[float] = Field(default_factory=list, description="Normalized bounding box `[x, y, w, h]`.")


class PartnerAnalysisOut(BaseModel):
    id: str = Field(description="Analysis handle reusable in `POST /api/v1/remake/jobs/upload`.")
    title: str
    width: int
    height: int
    fps: float
    duration_sec: float
    has_audio: bool
    analyze_sec: float | None = None
    people: list[PartnerDetectedPersonOut] = Field(default_factory=list)


class PartnerJobOut(BaseModel):
    job_id: str = Field(description="Server-assigned job ID.")
    external_job_id: str | None = Field(default=None, description="Caller idempotency key.")
    analysis_id: str | None = None
    preset: str = Field(description="Resolved inference preset (`fusion_4st` or `v11_8st`).")
    short_edge: int = Field(description="Target shorter side resolution (`480` or `736`).")
    stage: str = Field(
        description="Current stage: `queued`, `preprocessing`, `prompting`, `rendering`, `downloading`, `done`, or `failed`."
    )
    step: int = 0
    total_steps: int = 0
    message: str = ""
    duration_sec: float | None = None
    output_mb: float | None = None
    elapsed_sec: float | None = None
    cache_hit: bool = False
    deduplicated: bool = False
    status_url: str
    result_url: str | None = None
    error: str | None = None
    created_at: Any
    ready_at: Any | None = None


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
    max_people: int = Form(default=3, ge=1, le=3),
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
    api_key_id: str | None = Query(default=None),
) -> dict[str, Any]:
    return await remake.analytics_summary(
        days=days,
        api_key_id=api_key_id,
        frontend_base=_frontend_base(request, settings),
    )


@remake_router.patch("/jobs/{job_id}/qa")
async def update_remake_job_qa(
    job_id: str,
    body: RemakeJobQaIn,
    _admin: AdminCaller,
    remake: Remake,
) -> dict[str, Any]:
    return await remake.update_job_qa(job_id, qa_rating=body.qa_rating, qa_note=body.qa_note)


@remake_router.get("/api-keys")
async def list_remake_api_keys(_admin: AdminCaller, remake: Remake) -> list[dict[str, Any]]:
    return await remake.list_api_keys()


@remake_router.post("/api-keys", status_code=201)
async def create_remake_api_key(
    body: RemakeApiKeyCreateIn,
    admin: AdminCaller,
    remake: Remake,
) -> dict[str, Any]:
    return await remake.create_api_key(
        company_name=body.company_name,
        created_by_user_id=admin.user_id,
        webhook_url=body.webhook_url,
        note=body.note,
    )


@remake_router.patch("/api-keys/{key_id}")
async def update_remake_api_key(
    key_id: str,
    body: RemakeApiKeyPatchIn,
    _admin: AdminCaller,
    remake: Remake,
) -> dict[str, Any]:
    return await remake.update_api_key(
        key_id,
        company_name=body.company_name,
        is_active=body.is_active,
        webhook_url=body.webhook_url,
        note=body.note,
    )


@remake_router.delete("/api-keys/{key_id}", status_code=204)
async def delete_remake_api_key(key_id: str, _admin: AdminCaller, remake: Remake) -> None:
    await remake.delete_api_key(key_id)


# ---------------------------------------------------------------------------
# B2B Partner API (/api/v1/remake/*) + Public Scalar API Docs
# ---------------------------------------------------------------------------

_PARTNER_SCALAR_CONFIG = (
    '{"theme":"kepler","darkMode":true,"layout":"modern",'
    '"defaultHttpClient":{"targetKey":"shell","clientKey":"curl"}}'
)

_PARTNER_SCALAR_HTML = f"""<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>LOKI Remake Partner API Reference</title>
  </head>
  <body>
    <script
      id="api-reference"
      data-url="/api/v1/remake/openapi.json"
      data-configuration='{_PARTNER_SCALAR_CONFIG}'
    ></script>
    <script src="https://cdn.jsdelivr.net/npm/@scalar/api-reference"></script>
  </body>
</html>
"""

_PARTNER_API_DESCRIPTION = """
Character & face swap video inference API (`1–3` main characters, `736p` HD or `480p` fast).

### Authentication
Pass your company Bearer token on every API call (except `/health` and these docs):

```http
Authorization: Bearer rk_your_company_key
```

### Async Workflow (1–3 Main Characters)
1. *(Optional)* Upload a source clip to **`POST /api/v1/remake/analyses/upload`** to detect up to **3** most prominent people (`person_1`..`person_3`) and receive an `analysis_id`.
2. Submit a render via **`POST /api/v1/remake/jobs/upload`** passing `ref_images` (1–3 portraits) and either `analysis_id` + `target_person_ids` or a `video` file directly. Returns `202 Accepted` with `job_id`.
3. Poll **`GET /api/v1/remake/jobs/{job_id}`** until `stage == "done"` (or receive an asynchronous `webhook_url` callback).
4. Download the final MP4 from **`GET /api/v1/remake/jobs/{job_id}/result.mp4`**.

### Presets & Options
* `preset`: `auto` *(default — `fusion_4st` 4-step for 1 person, `v11_8st` 8-step for 2–3 people)*, `fusion_4st`, or `v11_8st`.
* `short_edge`: `736` *(HD, default)* or `480` *(fast draft)*.
* `external_job_id`: caller idempotency key (`deduplicated: true` on retries).

### Webhook Signature Verification (`X-Remake-Signature`)
If your key or request specifies a `webhook_url`, terminal `remake.completed` / `remake.failed` callbacks are signed with HMAC-SHA256 using your `webhook_secret`:

```python
import hashlib, hmac

def verify_remake_webhook(raw_body: bytes, header_sig: str, secret: str) -> bool:
    expected = "sha256=" + hmac.new(secret.encode(), raw_body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, header_sig)
```
""".strip()


async def require_partner_key(
    remake: Remake,
    creds: Annotated[HTTPAuthorizationCredentials | None, Depends(_PARTNER_BEARER)] = None,
) -> RemakeApiKeyRecord:
    token = (creds.credentials if creds else "").strip()
    if not token:
        raise HTTPException(401, "Missing Bearer API key")
    rec = await remake.authenticate_api_key(token)
    if rec is None:
        raise HTTPException(401, "Invalid or revoked API key")
    return rec


PartnerKey = Annotated[RemakeApiKeyRecord, Depends(require_partner_key)]


@remake_partner_router.get("/docs", include_in_schema=False, response_class=HTMLResponse)
async def partner_scalar_docs() -> HTMLResponse:
    return HTMLResponse(content=_PARTNER_SCALAR_HTML)


@remake_partner_router.get("/openapi.json", include_in_schema=False)
async def partner_openapi_spec(request: Request) -> dict[str, Any]:
    base_url = str(request.base_url).rstrip("/")
    spec = get_openapi(
        title="LOKI Remake Partner API",
        version="1.0.0",
        summary="B2B Character & Face Swap Video API (1–3 Characters, HD 736p).",
        description=_PARTNER_API_DESCRIPTION,
        routes=remake_partner_router.routes,
        servers=[{"url": base_url, "description": "Production Gateway"}],
    )
    return spec


@remake_partner_router.get(
    "/health",
    summary="Check service readiness",
    description="Unauthenticated health check for the B2B Remake gateway.",
)
async def partner_health(remake: Remake) -> dict[str, Any]:
    return {"status": "ok", "configured": remake.client.enabled}


@remake_partner_router.post(
    "/analyses/upload",
    status_code=201,
    response_model=PartnerAnalysisOut,
    summary="Detect up to 3 main characters in a video",
    description=(
        "Uploads a source video (`.mp4`, `.mov`, `.webm`, `.m4v`), detects up to 3 largest and most "
        "frequent people (`person_1`..`person_3`), and returns an `analysis_id` for targeted swapping."
    ),
)
async def partner_analyze_upload(
    key: PartnerKey,
    remake: Remake,
    video: UploadFile = File(...),
    title: str = Form(default=""),
    max_people: int = Form(default=3, ge=1, le=3),
) -> dict[str, Any]:
    data = await video.read()
    try:
        ana = await remake.analyze_video(
            owner_user_id=None,
            video_bytes=data,
            filename=video.filename or "clip.mp4",
            title=title or None,
            max_people=max_people,
            api_key_id=key.id,
            client_name=key.company_name,
        )
    except LokiNotConfiguredError as exc:
        raise HTTPException(503, str(exc)) from None
    except LokiApiError as exc:
        raise HTTPException(502, f"Upstream render error ({exc.status_code}): {exc.detail}") from None
    ana.pop("loki_analysis_id", None)
    ana.pop("source_url", None)
    return ana


@remake_partner_router.get(
    "/analyses/{analysis_id}",
    response_model=PartnerAnalysisOut,
    summary="Get detected characters for an analysis",
)
async def partner_get_analysis(analysis_id: str, key: PartnerKey, remake: Remake) -> dict[str, Any]:
    return await remake.get_partner_analysis(analysis_id, api_key_id=key.id)


@remake_partner_router.post(
    "/jobs/upload",
    status_code=202,
    response_model=PartnerJobOut,
    summary="Submit a face/character swap render job",
    description=(
        "Submit 1–3 reference portrait images (`ref_images` or `ref_image`) together with either "
        "`analysis_id` (+ optional `target_person_ids`) or a raw `video` file. Returns `202 Accepted`."
    ),
)
async def partner_create_job_upload(
    key: PartnerKey,
    remake: Remake,
    ref_image: UploadFile | None = File(default=None),
    ref_images: list[UploadFile] | None = File(default=None),
    video: UploadFile | None = File(default=None),
    analysis_id: str | None = Form(default=None),
    target_person_id: str | None = Form(default=None),
    target_person_ids: str | None = Form(default=None),
    title: str | None = Form(default=None),
    preset: Literal["auto", "fusion_4st", "v11_8st"] = Form(default="auto"),
    short_edge: int = Form(default=736),
    seed: int | None = Form(default=None, ge=0, le=2_147_483_647),
    webhook_url: str | None = Form(default=None),
    external_job_id: str | None = Form(default=None),
    use_cache: bool = Form(default=True),
) -> dict[str, Any]:
    if short_edge not in (480, 736):
        raise HTTPException(422, "short_edge must be 480 or 736")
    uploads = list(ref_images or []) + ([ref_image] if ref_image is not None else [])
    if not (1 <= len(uploads) <= 3):
        raise HTTPException(422, "Provide between 1 and 3 reference portrait files (ref_image or ref_images)")

    parsed_pids: list[str] | None = None
    if target_person_ids:
        raw = target_person_ids.strip()
        if raw.startswith("["):
            import json as _json

            try:
                loaded = _json.loads(raw)
                parsed_pids = [str(x).strip() for x in loaded if str(x).strip()]
            except Exception:
                raise HTTPException(422, "Invalid target_person_ids JSON") from None
        else:
            parsed_pids = [p.strip() for p in raw.split(",") if p.strip()]
    elif target_person_id:
        parsed_pids = [target_person_id.strip()]

    ref_blobs: list[tuple[str, bytes]] = []
    for uf in uploads:
        blob = await uf.read(MAX_REF_IMAGE_BYTES + 1)
        if not blob:
            raise HTTPException(422, "Empty reference image file")
        if len(blob) > MAX_REF_IMAGE_BYTES:
            raise HTTPException(413, "Reference image exceeds 15 MB limit")
        ref_blobs.append((uf.filename or "ref.jpg", blob))

    video_bytes = await video.read() if video is not None else None
    try:
        return await remake.start_partner_job_upload(
            key=key,
            ref_files=ref_blobs,
            video_bytes=video_bytes,
            video_filename=(video.filename if video else None) or "clip.mp4",
            analysis_id=analysis_id,
            target_person_ids=parsed_pids,
            title=title,
            preset=preset,
            short_edge=short_edge,
            seed=seed,
            webhook_url=webhook_url,
            external_job_id=external_job_id,
            use_cache=use_cache,
        )
    except LokiNotConfiguredError as exc:
        raise HTTPException(503, str(exc)) from None
    except LokiApiError as exc:
        raise HTTPException(502, f"Upstream render error ({exc.status_code}): {exc.detail}") from None


@remake_partner_router.get(
    "/jobs/{job_id}",
    response_model=PartnerJobOut,
    summary="Poll job status & progress",
)
async def partner_get_job(job_id: str, key: PartnerKey, remake: Remake) -> dict[str, Any]:
    return await remake.get_partner_job(job_id, api_key_id=key.id)


@remake_partner_router.get(
    "/jobs/{job_id}/result.mp4",
    summary="Download rendered MP4 video",
    responses={
        200: {
            "content": {"video/mp4": {"schema": {"type": "string", "format": "binary"}}},
            "description": "Rendered H.264/AAC MP4 video.",
        }
    },
)
async def partner_download_result(job_id: str, key: PartnerKey, remake: Remake) -> Response:
    video_bytes = await remake.get_partner_result_bytes(job_id, api_key_id=key.id)
    return Response(
        content=video_bytes,
        media_type="video/mp4",
        headers={"Content-Disposition": f'attachment; filename="remake_{job_id[:8]}.mp4"'},
    )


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
