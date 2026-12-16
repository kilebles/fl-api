"""LOKI Remake FastAPI routes: admin-only workspace endpoints + HMAC webhook + public share page."""

from __future__ import annotations

import uuid
from enum import IntEnum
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
remake_partner_router = APIRouter(prefix="/api/v1/remake", tags=["minimax3"])

_PARTNER_BEARER = HTTPBearer(
    auto_error=False,
    description="Bearer token (`rk_...`).",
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


class ShortEdgeTier(IntEnum):
    p480 = 480
    p736 = 736


ErrorCode = Literal["person_not_found", "too_many_refs", "moderation", "internal_error"]


class ErrorResponseOut(BaseModel):
    detail: str = Field(description="Human-readable error description.")
    error_code: ErrorCode = Field(
        description="Machine-readable error code: `person_not_found`, `too_many_refs`, `moderation`, or `internal_error`."
    )


class CostBreakdownOut(BaseModel):
    gpu_compute_usd: float = Field(default=0.0, description="Active GPU inference cost in USD.")
    gpu_boot_usd: float = Field(default=0.0, description="Cold container startup cost attributed to this job in USD.")
    gpu_idle_usd: float = Field(default=0.0, description="Post-job container scaledown idle tail cost (up to 60s) in USD.")
    cpu_usd: float = Field(default=0.0, description="CPU preprocessing/analysis cost in USD.")
    vlm_usd: float = Field(default=0.0, description="VLM prompting cost in USD.")
    total_usd: float = Field(default=0.0, description="Total compute cost in USD (0.0 on cache hit).")


class DetectedSubject(BaseModel):
    person_id: str = Field(description="Identifier of the detected person (`person_1`..`person_3`).")
    label: str = Field(description="Human-readable label describing the person.")
    description_en: str = Field(description="English scene description.")
    avatar_url: str | None = Field(
        default=None,
        description=(
            "Authenticated endpoint returning the 384x384 JPEG preview avatar "
            "(`GET /api/v1/remake/analyses/{analysis_id}/people/{person_id}.jpg`, Bearer token required)."
        ),
    )
    appearances: int = Field(description="Number of sampled frames where the person appears.")
    screen_time_ratio: float = Field(description="Fraction of sampled frames with this person (0..1).")
    bbox: list[float] = Field(default_factory=list, description="Normalized bounding box `[x, y, w, h]`.")


class AnalysisResponse(BaseModel):
    id: str = Field(description="Analysis handle reusable in `POST /api/v1/remake/jobs/upload`.")
    title: str
    width: int
    height: int
    fps: float
    duration_sec: float
    has_audio: bool
    analyze_sec: float | None = None
    people: list[DetectedSubject] = Field(default_factory=list)


class JobResponse(BaseModel):
    job_id: str = Field(description="Server-assigned job ID.")
    external_job_id: str | None = Field(default=None, description="Caller idempotency key.")
    analysis_id: str | None = None
    preset: str = Field(description="Resolved inference preset (`fusion_4st` or `v11_8st`).")
    short_edge: Literal[480, 736] = Field(description="Target shorter side resolution (`480` or `736`).")
    stage: str = Field(
        description="Current stage: `queued`, `preprocessing`, `prompting`, `rendering`, `downloading`, `done`, or `failed`."
    )
    step: int = 0
    total_steps: int = 0
    message: str = ""
    duration_sec: float | None = None
    output_mb: float | None = None
    elapsed_sec: float | None = None
    est_cost_usd: float | None = Field(
        default=None,
        description="Factual compute cost in USD (`0.0` on cache hit). Updated once `cost_finalized` becomes `true`.",
    )
    gpu_active_sec: float | None = Field(default=None, description="Active GPU execution time in seconds.")
    gpu_boot_sec: float | None = Field(default=None, description="Cold-start GPU boot time attributed to this job in seconds.")
    gpu_idle_sec: float | None = Field(default=None, description="Post-render idle scaledown tail attributed to this job in seconds.")
    cost_breakdown: CostBreakdownOut | None = Field(default=None, description="Component-level USD cost breakdown.")
    cost_finalized: bool = Field(
        default=False,
        description="`true` once any post-job container scaledown idle tail (~60–90s after `done`) has been reconciled.",
    )
    cache_hit: bool = False
    deduplicated: bool = False
    status_url: str
    result_url: str | None = None
    error: str | None = None
    error_code: ErrorCode | None = Field(
        default=None,
        description="Machine-readable error code when `stage == 'failed'`: `person_not_found`, `too_many_refs`, `moderation`, or `internal_error`.",
    )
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
    <title>minimax3 API</title>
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
Video character swap inference API (`minimax3`, 1–3 subjects, `736p` / `480p`).

### Auth
```http
Authorization: Bearer rk_...
```

### Flow (Submit + Polling or Webhook)
1. *(Optional)* `POST /api/v1/remake/analyses/upload` — upload source clip, detect up to 3 main subjects (`person_1`..`person_3`, ranked by face size × screen time), get `analysis_id` + preview `avatar_url`s (`~3–8s`).
2. `POST /api/v1/remake/jobs/upload` — send 1–3 reference portraits (`ref_images` or `ref_image`) with `analysis_id` (+ optional `target_person_ids`) or raw `video`. Returns `202` with `job_id`.
3. `GET /api/v1/remake/jobs/{job_id}` — poll every `5–10s` until `stage == "done"` or `"failed"` (polling is CPU/DB-only; `webhook_url` is optional).
4. `GET /api/v1/remake/jobs/{job_id}/result.mp4` — download MP4.

### Input Limits & Normalization
* **Video**: `.mp4`, `.mov`, `.webm`, `.m4v`, max **80 MB**. Any ffmpeg-decodable codec/fps/resolution; normalized internally to `24 fps` CFR and rounded to multiples of `32` px (`short_edge`: `736` or `480`; upscaled if source shorter side is smaller; max pixel area `736×1280` / `480×832`). Aspect ratio clamped to `1:2.31..2.31:1`; black letterbox bars auto-cropped.
* **Duration**: clips longer than `14.375s` (`345 frames @ 24fps`) are automatically trimmed to `14.375s`; clips shorter than `3.75s` (`90f`) are padded internally during inference and trimmed back to original duration.
* **Reference Photos**: `1–3` files (`.jpg`, `.jpeg`, `.png`, `.webp`), max **15 MB** each, min side `>= 32px` (recommended `>= 512px`, single clear face). EXIF rotation is corrected and head+hair are auto-cropped (if multiple faces appear in a photo, the largest face is picked).
* **Output**: aspect ratio matches the active frame (`div32`); original audio is preserved as AAC `192 kbps` (trimmed if video exceeded `14.375s`; silent inputs produce silent MP4).

### Subject Selection
* **No `analysis_id`, 1 photo**: runs auto-analysis and replaces the most prominent subject (`people[0]`). Returns `422` if no faces are found.
* **2–3 photos without `target_person_ids`**: mapped in `people[0..N-1]` prominence order (`422` if fewer faces are detected than uploaded portraits).
* **`target_person_ids`**: comma-separated (`person_1,person_2`) or JSON list (`["person_1","person_2"]`); order strictly matches `ref_images`.
* **Avatars**: fetch 384×384 previews via `GET /api/v1/remake/analyses/{analysis_id}/people/{person_id}.jpg` with the same Bearer token.

### Concurrency, Timeouts & Cost Tracking
* **Presets**: `auto` (`fusion_4st` 4-step for 1 subject; `v11_8st` 8-step for 2–3), `fusion_4st`, `v11_8st`.
* **Concurrency & Queue**: up to `20` parallel GPU workers; excess jobs queue automatically (no `429` overflow error).
* **Cold start**: `~40–70s` when scaling from zero; warm containers start immediately. Execution timeout is `30 min` (`1800s`); a `35 min` client timeout gives clean margin.
* **Cost telemetry**: `GET /api/v1/remake/jobs/{job_id}` exposes `est_cost_usd`, `gpu_active_sec`, `gpu_boot_sec`, `gpu_idle_sec`, `cost_breakdown`, and `cost_finalized` (`true` ~60–90s after `done`).

### Caching, Retries & Retention
* **`external_job_id`**: persistent per API key. Repeating the same `external_job_id` always returns the original job (`deduplicated: true`) even if it `failed` or parameters differ — pass a new `external_job_id` (e.g. `id:retry2`) for retries.
* **`use_cache`**: controls VLM prompt cache + 24h identical-render deduplication (`cache_hit: true`, `$0`). For a fresh generation on identical files, set BOTH `use_cache=false` **and** a new `seed` (default `seed` is fixed when omitted).
* **Retention**: upstream inference scratch/result caches expire after `24 hours`; gateway object storage keeps uploaded sources, photos, analyses, avatars, and `result.mp4` persistently without auto-deletion.

### Error Codes (`422` & `stage == "failed"`)
Both `HTTP 422` responses and failed jobs (`GET /api/v1/remake/jobs/{job_id}` or `remake.failed` webhooks) include a machine-readable `error_code` field:
* `person_not_found`: no target face detected in the clip or unknown `target_person_id`.
* `too_many_refs`: fewer subjects detected than uploaded reference photos, >3 photos, or mismatched `target_person_ids` length.
* `moderation`: rejected by safety moderation (no separate pre-moderation step; returned only on safety rejections).
* `internal_error`: other validation or rendering failures.

### Webhook Signature (`X-Remake-Signature`)
When `webhook_url` is set, `remake.completed` / `remake.failed` payloads are signed with HMAC-SHA256:

```python
import hashlib, hmac

def verify_signature(raw_body: bytes, header_sig: str, secret: str) -> bool:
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
async def v1_scalar_docs() -> HTMLResponse:
    return HTMLResponse(content=_PARTNER_SCALAR_HTML)


@remake_partner_router.get("/openapi.json", include_in_schema=False)
async def v1_openapi_spec(request: Request) -> dict[str, Any]:
    base_url = str(request.base_url).rstrip("/")
    spec = get_openapi(
        title="minimax3",
        version="1.0.0",
        summary="Video character swap inference API (1–3 subjects, 736p / 480p).",
        description=_PARTNER_API_DESCRIPTION,
        routes=remake_partner_router.routes,
        servers=[{"url": base_url, "description": "API"}],
    )
    return spec


@remake_partner_router.get(
    "/health",
    operation_id="health",
    summary="Check service readiness",
    description="Service health check.",
)
async def v1_health(remake: Remake) -> dict[str, Any]:
    return {"status": "ok", "configured": remake.client.enabled}


@remake_partner_router.post(
    "/analyses/upload",
    operation_id="analyzeVideo",
    status_code=201,
    response_model=AnalysisResponse,
    summary="Detect up to 3 main subjects in a video",
    description=(
        "Uploads a source video (`.mp4`, `.mov`, `.webm`, `.m4v`), detects up to 3 largest and most "
        "frequent subjects (`person_1`..`person_3`), and returns an `analysis_id` for targeted swapping."
    ),
    responses={
        422: {"model": ErrorResponseOut, "description": "Validation error with machine-readable `error_code`."}
    },
)
async def v1_analyze_upload(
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
    except LokiNotConfiguredError:
        raise HTTPException(503, "Inference backend unavailable") from None
    except LokiApiError as exc:
        raise HTTPException(502, f"Upstream render error ({exc.status_code}): {exc.detail}") from None
    return remake.serialize_partner_analysis(ana)


@remake_partner_router.get(
    "/analyses/{analysis_id}",
    operation_id="getAnalysis",
    response_model=AnalysisResponse,
    summary="Get detected subjects for an analysis",
)
async def v1_get_analysis(analysis_id: str, key: PartnerKey, remake: Remake) -> dict[str, Any]:
    return await remake.get_partner_analysis(analysis_id, api_key_id=key.id)


@remake_partner_router.get(
    "/analyses/{analysis_id}/people/{person_id}.jpg",
    operation_id="getSubjectAvatar",
    summary="Download detected subject preview JPEG",
    description="Returns the 384x384 cropped JPEG portrait preview for a detected `person_id`.",
    responses={
        200: {
            "content": {"image/jpeg": {"schema": {"type": "string", "format": "binary"}}},
            "description": "384x384 subject preview JPEG.",
        }
    },
)
async def v1_get_subject_avatar(
    analysis_id: str,
    person_id: str,
    key: PartnerKey,
    remake: Remake,
) -> Response:
    img_bytes = await remake.get_partner_avatar_bytes(analysis_id, person_id, api_key_id=key.id)
    return Response(content=img_bytes, media_type="image/jpeg")


@remake_partner_router.post(
    "/jobs/upload",
    operation_id="createJob",
    status_code=202,
    response_model=JobResponse,
    summary="Submit a character swap render job",
    description=(
        "Submit 1–3 reference portrait images (`ref_images` or `ref_image`) together with either "
        "`analysis_id` (+ optional `target_person_ids`) or a raw `video` file. Returns `202 Accepted`."
    ),
    responses={
        422: {"model": ErrorResponseOut, "description": "Domain validation error with machine-readable `error_code`."}
    },
)
async def v1_create_job_upload(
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
    short_edge: ShortEdgeTier = Form(
        default=ShortEdgeTier.p736,
        description="Target shorter side in pixels (`480` fast or `736` HD). Upscaled if source is smaller.",
    ),
    seed: int | None = Form(
        default=None,
        ge=0,
        le=2_147_483_647,
        description="Deterministic RNG seed. Pass a new seed together with `use_cache=false` to get a different variation.",
    ),
    webhook_url: str | None = Form(default=None),
    external_job_id: str | None = Form(
        default=None,
        description="Caller idempotency key. Repeated requests return the existing job even if it failed; pass a fresh key on retry.",
    ),
    use_cache: bool = Form(
        default=True,
        description="Enable VLM prompt cache + 24h identical-render deduplication (`cache_hit: true`).",
    ),
) -> dict[str, Any]:
    uploads = list(ref_images or []) + ([ref_image] if ref_image is not None else [])
    if not (1 <= len(uploads) <= 3):
        raise RemakeError(
            "Provide between 1 and 3 reference portrait files (ref_image or ref_images)",
            error_code="too_many_refs",
        )

    parsed_pids: list[str] | None = None
    if target_person_ids:
        raw = target_person_ids.strip()
        if raw.startswith("["):
            import json as _json

            try:
                loaded = _json.loads(raw)
                parsed_pids = [str(x).strip() for x in loaded if str(x).strip()]
            except Exception:
                raise RemakeError("Invalid target_person_ids JSON", error_code="internal_error") from None
        else:
            parsed_pids = [p.strip() for p in raw.split(",") if p.strip()]
    elif target_person_id:
        parsed_pids = [target_person_id.strip()]

    ref_blobs: list[tuple[str, bytes]] = []
    for uf in uploads:
        blob = await uf.read(MAX_REF_IMAGE_BYTES + 1)
        if not blob:
            raise RemakeError("Empty reference image file", error_code="internal_error")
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
            short_edge=int(short_edge),
            seed=seed,
            webhook_url=webhook_url,
            external_job_id=external_job_id,
            use_cache=use_cache,
        )
    except LokiNotConfiguredError:
        raise HTTPException(503, "Inference backend unavailable") from None
    except LokiApiError as exc:
        raise HTTPException(502, f"Upstream render error ({exc.status_code}): {exc.detail}") from None


@remake_partner_router.get(
    "/jobs/{job_id}",
    operation_id="getJob",
    response_model=JobResponse,
    summary="Poll job status & progress",
)
async def v1_get_job(job_id: str, key: PartnerKey, remake: Remake) -> dict[str, Any]:
    return await remake.get_partner_job(job_id, api_key_id=key.id)


@remake_partner_router.get(
    "/jobs/{job_id}/result.mp4",
    operation_id="downloadResult",
    summary="Download rendered MP4 video",
    responses={
        200: {
            "content": {"video/mp4": {"schema": {"type": "string", "format": "binary"}}},
            "description": "Rendered H.264/AAC MP4 video.",
        }
    },
)
async def v1_download_result(job_id: str, key: PartnerKey, remake: Remake) -> Response:
    video_bytes = await remake.get_partner_result_bytes(job_id, api_key_id=key.id)
    return Response(
        content=video_bytes,
        media_type="video/mp4",
        headers={"Content-Disposition": f'attachment; filename="{job_id[:8]}.mp4"'},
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
