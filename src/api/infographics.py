"""/api/infographics: animated cards of the people, places and artifacts of a scenario."""

import json
import re
from datetime import datetime
from pathlib import PurePosixPath
from typing import Annotated

from fastapi import APIRouter, Depends, Form, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from src.api.auth import Caller
from src.core.time import UtcDatetime
from src.infographics.categories import CATEGORIES
from src.infographics.service import InfographicRunRecord, InfographicsService
from src.storage.zip_stream import stream_zip, zip_headers

MAX_DOC_BYTES = 10 * 1024**2

router = APIRouter(prefix="/api/infographics")


def get_service(request: Request) -> InfographicsService:
    return request.app.state.infographics


Service = Annotated[InfographicsService, Depends(get_service)]


class Category(BaseModel):
    id: str
    label: str


class Card(BaseModel):
    id: str
    name: str
    years: str
    category: str
    paragraph_number: int
    paragraph: str
    image_url: str | None
    video_url: str | None
    download_url: str | None


class RunSummary(BaseModel):
    id: str
    project_id: str | None
    scenario_name: str
    categories: list[str]
    one_per_person: bool
    state: str
    done: int
    total: int
    found: int
    error: str | None
    created_at: UtcDatetime
    finished_at: UtcDatetime | None


class RunDetail(RunSummary):
    cards: list[Card]


def _summary(record: InfographicRunRecord) -> dict:
    return {
        "id": record.id,
        "project_id": record.project_id,
        "scenario_name": record.scenario_name,
        "categories": record.categories,
        "one_per_person": record.one_per_person,
        "state": record.state,
        "done": record.done,
        "total": record.total,
        "found": record.found,
        "error": record.error,
        "created_at": record.created_at,
        "finished_at": record.finished_at,
    }


def _subjects(raw: str) -> list[dict]:
    try:
        data = json.loads(raw)
    except ValueError:
        raise HTTPException(422, "subjects must be JSON") from None
    if not isinstance(data, list) or not data or len(data) > 500:
        raise HTTPException(422, "subjects must be a list of 1–500 items")
    out, keys = [], set()
    for d in data:
        if not isinstance(d, dict) or not str(d.get("name") or "").strip():
            raise HTTPException(422, "every subject needs a name")
        key = str(d.get("key") or "").strip()
        if not re.fullmatch(r"[\w.-]{1,40}", key) or key in keys:
            raise HTTPException(422, f"bad or repeated subject key: {key or '—'}")
        keys.add(key)
        category = str(d.get("category") or "people")
        if category not in CATEGORIES:
            raise HTTPException(422, f"category must be one of {', '.join(CATEGORIES)}")
        try:
            number = int(d.get("paragraph_number") or 0)
        except (TypeError, ValueError):
            raise HTTPException(422, "paragraph_number must be a number") from None
        out.append({"key": key, "paragraph_number": number, "paragraph": str(d.get("paragraph") or "")[:4000],
                    "name": str(d["name"]).strip()[:200], "query": str(d.get("query") or d["name"]).strip()[:300],
                    "category": category})
    return out


@router.get("/categories")
async def categories() -> list[Category]:
    return [Category(id=c.id, label=c.label) for c in CATEGORIES.values()]


@router.get("/runs")
async def list_runs(service: Service, caller: Caller, project_id: str | None = None) -> list[RunSummary]:
    return [RunSummary(**_summary(r)) for r in await service.runs(project_id=project_id, user_id=caller.user_id)]


@router.post("/runs", status_code=201)
async def create_run(
    service: Service,
    request: Request,
    caller: Caller,
    file: UploadFile | None = None,
    categories: Annotated[str, Form()] = "people",
    one_per_person: Annotated[bool, Form()] = False,
    project_id: Annotated[str | None, Form()] = None,
    subjects: Annotated[str | None, Form()] = None,
    title: Annotated[str | None, Form()] = None,
    priority: Annotated[bool, Form()] = False,
) -> RunSummary:
    """Find the subjects of a scenario (.docx) and render a card for each; takes from minutes to hours.

    `subjects` instead of a file — an order of the reels brain: a JSON list of
    {key, paragraph_number, paragraph, name, query, category}; no detection, one card per item named by its key.
    `priority` (subjects only) — the brain's order for a new user's first video: first in the queue, may start beyond
    the parallel runs, doesn't wait for another run's search."""
    if project_id:
        await request.app.state.projects.get(project_id, user_id=caller.user_id)
    if subjects is not None:
        items = _subjects(subjects)
        record = await service.create(
            (title or "subjects")[:200], json.dumps(items, ensure_ascii=False).encode(),
            sorted({i["category"] for i in items}), False, project_id or None, user_id=caller.user_id, subjects=True,
            priority=priority,
        )
        return RunSummary(**_summary(record))
    if file is None:
        raise HTTPException(422, "send a scenario .docx or subjects")
    name = file.filename or "scenario.docx"
    if not name.lower().endswith(".docx"):
        raise HTTPException(422, "scenario must be .docx")
    chosen = [c.strip() for c in categories.split(",") if c.strip()]
    unknown = [c for c in chosen if c not in CATEGORIES]
    if not chosen or unknown:
        raise HTTPException(422, f"categories must be some of {', '.join(CATEGORIES)}")
    data = await file.read(MAX_DOC_BYTES + 1)
    if len(data) > MAX_DOC_BYTES:
        raise HTTPException(413, "file is larger than 10 MB")
    record = await service.create(
        PurePosixPath(name).stem, data, chosen, one_per_person, project_id or None, user_id=caller.user_id
    )
    return RunSummary(**_summary(record))


@router.get("/runs/{run_id}")
async def get_run(run_id: str, service: Service, request: Request, caller: Caller) -> RunDetail:
    scope = None if caller.is_admin else caller.user_id
    record = await service.run(run_id, user_id=scope)
    objects = request.app.state.objects
    cards = [
        Card(
            id=e["id"],
            name=e["name"],
            years=e["years"],
            category=e["category"],
            paragraph_number=e["paragraph_number"],
            paragraph=e["paragraph"],
            image_url=objects.url(e["image_key"]) if e.get("image_key") else None,
            video_url=objects.url(e["video_key"]) if e.get("video_key") else None,
            download_url=objects.url(e["video_key"], download_name=f"{e['id']} {e['name']}.mp4") if e.get("video_key") else None,
        )
        for e in record.entries
    ]
    return RunDetail(**_summary(record), cards=cards)


@router.get("/runs/{run_id}/zip")
async def run_zip(run_id: str, service: Service, request: Request, caller: Caller) -> StreamingResponse:
    """Stream all rendered card videos (or source images) of an infographic run as a ZIP archive."""
    scope = None if caller.is_admin else caller.user_id
    record = await service.run(run_id, user_id=scope)
    items: list[tuple[str, str]] = []
    for e in record.entries:
        safe_name = str(e.get("name", "")).replace("/", "-").replace("\\", "-").strip()
        if e.get("video_key"):
            items.append((f"{e['id']} {safe_name}.mp4", e["video_key"]))
        elif e.get("image_key"):
            suffix = PurePosixPath(e["image_key"]).suffix or ".jpg"
            items.append((f"{e['id']} {safe_name}{suffix}", e["image_key"]))
    if not items:
        raise HTTPException(404, "no files to download")
    return StreamingResponse(
        stream_zip(request.app.state.objects, items),
        media_type="application/zip",
        headers=zip_headers(f"{record.scenario_name}.zip", f"infographics_{run_id}.zip"),
    )


@router.post("/runs/{run_id}/retry")
async def retry_run(run_id: str, service: Service, caller: Caller) -> RunSummary:
    scope = None if caller.is_admin else caller.user_id
    if not await service.retry(run_id, user_id=scope):
        raise HTTPException(409, "only failed runs can be retried")
    return RunSummary(**_summary(await service.run(run_id, user_id=scope)))


@router.get("/runs/{run_id}/log")
async def get_run_log(run_id: str, service: Service, caller: Caller, lines: int = 80) -> dict[str, list[str]]:
    scope = None if caller.is_admin else caller.user_id
    return {"lines": await service.log_lines(run_id, limit=lines, user_id=scope)}


@router.delete("/runs/{run_id}", status_code=204)
async def delete_run(run_id: str, service: Service, caller: Caller) -> None:
    scope = None if caller.is_admin else caller.user_id
    await service.delete(run_id, user_id=scope)
