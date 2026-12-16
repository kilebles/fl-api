"""/api/gpu/cards: the GPU worker (render-pc) takes card renders — services only (`API_TOKEN` / the gateway's `svc`).

The worker reaches it through motionpr.org (Caddy `/api/*` → this API on Windows) with the same token as the reels
and montage queues: heartbeat → claim → GET the card images → POST every clip → progress keeps the lease → complete or
fail. A job that is no longer this worker's answers 409 — the worker stops rendering it.
"""

from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.api.auth import Principal, get_principal
from src.infographics.gpu import CardsGpu, GpuJobGone


async def require_service(principal: Annotated[Principal, Depends(get_principal)]) -> Principal:
    if not principal.is_service:
        raise HTTPException(403, "Только для сервисов")
    return principal


router = APIRouter(prefix="/api/gpu/cards", dependencies=[Depends(require_service)])


def get_gpu(request: Request) -> CardsGpu:
    return request.app.state.infographics.gpu


Gpu = Annotated[CardsGpu, Depends(get_gpu)]


class Heartbeat(BaseModel):
    worker_id: str = "render-pc"
    name: str = ""
    host: str = ""
    gpu_name: str = ""
    remotion: bool = False
    free_gb: float = 0.0
    capabilities: list[str] = Field(default_factory=list)
    active_jobs: list[str] = Field(default_factory=list)
    version: str = ""
    paused: bool = False


class Claim(BaseModel):
    worker_id: str = "render-pc"
    free_gb: float = 0.0


class Progress(BaseModel):
    worker_id: str = "render-pc"
    done: int | None = None


class Finish(BaseModel):
    worker_id: str = "render-pc"
    error: str | None = None


def _gone(jid: str) -> HTTPException:
    return HTTPException(409, f"Задача {jid} больше не у этого воркера")


@router.get("/status")
async def status(gpu: Gpu) -> dict[str, Any]:
    return gpu.status()


@router.post("/heartbeat")
async def heartbeat(body: Heartbeat, gpu: Gpu) -> dict[str, Any]:
    gpu.heartbeat(body.model_dump())
    return {"ok": True, "available": gpu.available()}


@router.post("/claim")
async def claim(body: Claim, gpu: Gpu) -> dict[str, Any]:
    job = gpu.claim(body.worker_id, body.free_gb)
    return {"job": job.view() if job else None}


@router.post("/jobs/{jid}/progress")
async def progress(jid: str, body: Progress, gpu: Gpu) -> dict[str, bool]:
    try:
        gpu.progress(jid, body.worker_id, body.done)
    except GpuJobGone:
        raise _gone(jid) from None
    return {"ok": True}


@router.get("/jobs/{jid}/files/{name}")
async def image(jid: str, name: str, gpu: Gpu, worker_id: str = "render-pc") -> FileResponse:
    try:
        path = gpu.image(jid, worker_id, name)
    except GpuJobGone:
        raise _gone(jid) from None
    except (FileNotFoundError, ValueError):
        raise HTTPException(404, "Нет такого файла") from None
    return FileResponse(path, media_type="image/jpeg")


@router.post("/jobs/{jid}/upload/{name}")
async def upload(jid: str, name: str, request: Request, gpu: Gpu, worker_id: str = "render-pc") -> dict[str, Any]:
    """A finished clip, raw bytes: written beside and renamed, so the run never moves a half-written file."""
    try:
        dest = gpu.upload_path(jid, worker_id, name)
    except GpuJobGone:
        raise _gone(jid) from None
    except ValueError:
        raise HTTPException(400, "Плохое имя файла") from None
    part = dest.with_name(dest.name + ".upload")
    size = 0
    try:
        with part.open("wb") as f:
            async for chunk in request.stream():
                f.write(chunk)
                size += len(chunk)
        if size == 0:
            raise HTTPException(400, "Пустой файл")
        part.replace(dest)
    finally:
        part.unlink(missing_ok=True)
    return {"ok": True, "size": size}


@router.post("/jobs/{jid}/complete")
async def complete(jid: str, body: Finish, gpu: Gpu) -> dict[str, bool]:
    try:
        gpu.finish(jid, body.worker_id)
    except GpuJobGone:
        raise _gone(jid) from None
    return {"ok": True}


@router.post("/jobs/{jid}/fail")
async def fail(jid: str, body: Finish, gpu: Gpu) -> dict[str, bool]:
    try:
        gpu.finish(jid, body.worker_id, body.error or "failed")
    except GpuJobGone:
        raise _gone(jid) from None
    return {"ok": True}
