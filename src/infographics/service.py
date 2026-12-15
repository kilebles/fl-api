"""Infographic runs: scenario .docx → subjects with Wikimedia images → one animated card per subject.

Both stages run as subprocesses — the subject search is blocking code with long
throttles, the render is Node + Chrome — and report progress with PROGRESS lines in
the run's log. Up to `infographics_parallel_runs` runs go at once: the search stage one run at a time
(Wikimedia throttles per process — two searches would double the request rate), renders side by side with the
Chrome tabs split between them (rendering is CPU-bound) — one run's render overlaps the next one's search.
"""

import asyncio
import contextlib
import json
import os
import re
import shutil
import sys
import time
import uuid
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from loguru import logger
from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Integer,
    String,
    Text,
    delete,
    func,
    or_,
    select,
    update,
)
from sqlalchemy.orm import Mapped, defer, mapped_column

from src.core.db import Base, Database
from src.core.settings import Settings
from src.core.time import utcnow
from src.infographics.gpu import CardsGpu
from src.storage.objects import ObjectStore

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_PROGRESS = re.compile(r"PROGRESS (images|render) (\d+)/(\d+)(?: found=(\d+))?")
POLL_SECONDS = 3.0


class InfographicState(StrEnum):
    QUEUED = "queued"
    SEARCHING = "searching"
    RENDERING = "rendering"
    DONE = "done"
    FAILED = "failed"


ACTIVE_STATES = (InfographicState.QUEUED.value, InfographicState.SEARCHING.value, InfographicState.RENDERING.value)


class InfographicRunRecord(Base):
    __tablename__ = "infographic_runs"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    user_id: Mapped[str | None] = mapped_column(String(32), index=True, default=None)
    project_id: Mapped[str | None] = mapped_column(String(32), index=True)
    scenario_name: Mapped[str] = mapped_column(String(300))
    scenario_key: Mapped[str] = mapped_column(String(400))
    categories: Mapped[list[str]] = mapped_column(JSON)
    one_per_person: Mapped[bool] = mapped_column(Boolean, default=False)
    state: Mapped[str] = mapped_column(String(16), index=True)
    done: Mapped[int] = mapped_column(Integer, default=0)
    total: Mapped[int] = mapped_column(Integer, default=0)
    found: Mapped[int] = mapped_column(Integer, default=0)
    entries: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime)
    # fl-reel: a new user's first video (the site's onboarding) — first in the queue, may start beyond the parallel
    # runs and searches without waiting for another run's search (its order is a card or two)
    priority: Mapped[bool | None] = mapped_column(Boolean, default=False)


class NotFoundError(LookupError):
    pass


class StageError(RuntimeError):
    pass


def _key(run_id: str, name: str) -> str:
    return f"infographics/{run_id}/{name}"


def _entries(scenario_json: Path) -> list[dict[str, Any]]:
    """One card per subject that has an image, keyed by the image stem (`<paragraph>.<n>`)."""
    cards = []
    for entry in json.loads(scenario_json.read_text(encoding="utf-8")):
        images = entry.get("images") or []
        if not images:
            continue
        image = images[0]["file"]
        cards.append({
            "id": entry.get("key") or Path(image).stem,
            "name": entry["personality"]["name"],
            "years": entry["personality"].get("years") or "",
            "category": entry.get("category", "people"),
            "paragraph_number": entry["paragraph_number"],
            "paragraph": entry["paragraph"],
            "image_file": image,
            "image_key": None,
            "video_key": None,
        })
    return cards


class InfographicsService:
    def __init__(self, db: Database, objects: ObjectStore, settings: Settings, gpu: CardsGpu | None = None) -> None:
        self._session = db.session
        self.gpu = gpu or CardsGpu(enabled=settings.gpu_cards)
        self._gpu_claim_wait = settings.gpu_cards_claim_wait
        self._objects = objects
        self._work_dir = (settings.work_dir / "infographics").resolve()
        self._renderer_dir = settings.renderer_dir.resolve()
        self._concurrency = settings.render_concurrency
        self._parallel = max(1, settings.infographics_parallel_runs)
        self._wake = asyncio.Event()
        self._worker: asyncio.Task | None = None
        self._running: dict[str, asyncio.Task] = {}
        self._search_lock = asyncio.Lock()
        self._extra: str | None = None  # a priority run started beyond the parallel runs
        self._rendering = 0
        self._stopping = False

    async def start(self) -> None:
        self._stopping = False
        async with self._session() as session:
            await session.execute(
                update(InfographicRunRecord)
                .where(
                    or_(
                        InfographicRunRecord.state.in_(ACTIVE_STATES[1:]),
                        (InfographicRunRecord.state == InfographicState.FAILED.value)
                        & (InfographicRunRecord.error.like("%exited with code -15%")),
                    )
                )
                .values(state=InfographicState.QUEUED.value, error=None, finished_at=None)
            )
            await session.commit()
        self._worker = asyncio.create_task(self._run_forever(), name="infographics")

    async def stop(self) -> None:
        self._stopping = True
        tasks: list[asyncio.Task] = []
        for task in list(self._running.values()):
            task.cancel()
            tasks.append(task)
        if self._worker is not None:
            self._worker.cancel()
            tasks.append(self._worker)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def runs(
        self, limit: int = 100, project_id: str | None = None, user_id: str | None = None
    ) -> list[InfographicRunRecord]:
        query = (
            select(InfographicRunRecord)
            .options(defer(InfographicRunRecord.entries))
            .order_by(InfographicRunRecord.created_at.desc())
            .limit(limit)
        )
        if user_id is not None:
            query = query.where(InfographicRunRecord.user_id == user_id)
        if project_id is not None:
            query = query.where(InfographicRunRecord.project_id == project_id)
        async with self._session() as session:
            return list(await session.scalars(query))

    async def run(self, run_id: str, user_id: str | None = None) -> InfographicRunRecord:
        async with self._session() as session:
            record = await session.get(InfographicRunRecord, run_id)
        if record is None or (user_id is not None and record.user_id != user_id):
            raise NotFoundError(f"infographic run {run_id}")
        return record

    async def log_lines(self, run_id: str, limit: int = 80, user_id: str | None = None) -> list[str]:
        await self.run(run_id, user_id=user_id)
        log_path = self._work_dir / run_id / "log.txt"
        if not log_path.is_file():
            return []
        raw = await asyncio.to_thread(log_path.read_text, "utf-8", "replace")
        lines = [ln for ln in raw.splitlines() if ln.strip()]
        return lines[-max(1, min(limit, 500)) :]

    async def create(
        self,
        scenario_name: str,
        content: bytes,
        categories: list[str],
        one_per_person: bool,
        project_id: str | None = None,
        user_id: str | None = None,
        subjects: bool = False,
        priority: bool = False,
    ) -> InfographicRunRecord:
        """subjects=True — content is a JSON list of given subjects (no detection), see main.py --subjects.
        priority=True — a new user's first video (fl-reel): first in the queue, one run beyond the parallel runs,
        no waiting for another run's search."""
        run_id = uuid.uuid4().hex[:12]
        name = "subjects.json" if subjects else "scenario.docx"
        scenario_key = _key(run_id, name)
        await self._objects.put(content, scenario_key, name)
        record = InfographicRunRecord(
            id=run_id,
            user_id=user_id,
            project_id=project_id,
            scenario_name=scenario_name,
            scenario_key=scenario_key,
            categories=categories,
            one_per_person=one_per_person,
            state=InfographicState.QUEUED.value,
            entries=[],
            created_at=utcnow(),
            priority=priority,
        )
        async with self._session() as session:
            session.add(record)
            await session.commit()
        self._wake.set()
        return record

    async def retry(self, run_id: str, user_id: str | None = None) -> bool:
        record = await self.run(run_id, user_id=user_id)
        if record.state != InfographicState.FAILED.value:
            return False
        await self._set(run_id, state=InfographicState.QUEUED.value, error=None, finished_at=None)
        self._wake.set()
        return True

    async def delete(self, run_id: str, user_id: str | None = None) -> None:
        await self.run(run_id, user_id=user_id)
        task = self._running.get(run_id)
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await self._objects.delete_prefix(f"infographics/{run_id}/")
        async with self._session() as session:
            await session.execute(delete(InfographicRunRecord).where(InfographicRunRecord.id == run_id))
            await session.commit()
        shutil.rmtree(self._work_dir / run_id, ignore_errors=True)

    async def _set(self, run_id: str, **values: Any) -> None:
        async with self._session() as session:
            await session.execute(update(InfographicRunRecord).where(InfographicRunRecord.id == run_id).values(**values))
            await session.commit()

    async def _next(self, priority_only: bool = False) -> str | None:
        query = (
            select(InfographicRunRecord.id)
            .where(InfographicRunRecord.state == InfographicState.QUEUED.value)
            .order_by(func.coalesce(InfographicRunRecord.priority, False).desc(), InfographicRunRecord.created_at)
            .limit(1)
        )
        if priority_only:
            query = query.where(InfographicRunRecord.priority.is_(True))
        if self._running:  # a resumed run keeps «queued» until its render starts
            query = query.where(InfographicRunRecord.id.not_in(list(self._running)))
        async with self._session() as session:
            return await session.scalar(query)

    async def _run_forever(self) -> None:
        while True:
            self._wake.clear()
            while len(self._running) < self._parallel:
                run_id = await self._next()
                if run_id is None:
                    break
                self._launch(run_id)
            # a first video's run doesn't wait for a long run of a batch of reels: one beyond the parallel runs
            if len(self._running) >= self._parallel and not self._extra and (run_id := await self._next(True)):
                self._extra = run_id
                self._launch(run_id)
            await self._wake.wait()

    def _launch(self, run_id: str) -> None:
        task = asyncio.create_task(self._execute(run_id), name=f"infographic_{run_id}")
        self._running[run_id] = task
        task.add_done_callback(lambda t, rid=run_id: self._finished(rid, t))

    def _finished(self, run_id: str, task: asyncio.Task) -> None:
        if self._running.get(run_id) is task:
            del self._running[run_id]
        if self._extra == run_id:
            self._extra = None
        if not task.cancelled() and task.exception() is not None:
            logger.error(f"[infographics] run {run_id} crashed: {task.exception()!r}")
        self._wake.set()

    async def _execute(self, run_id: str) -> None:
        record = await self.run(run_id)
        work = self._work_dir / run_id
        scenario_dir, videos_dir = work / "scenario", work / "videos"
        log_path = work / "log.txt"
        given = record.scenario_key.endswith("/subjects.json")  # an order of the reels brain: no detection
        docx = work / ("subjects.json" if given else "scenario.docx")
        work.mkdir(parents=True, exist_ok=True)
        videos_dir.mkdir(exist_ok=True)
        scenario_json = scenario_dir / "scenario.json"
        try:
            if not docx.exists():
                await self._objects.download(record.scenario_key, docx)

            if not scenario_json.exists():
                # the run stays «queued» while another one searches; a priority run (a card or two) doesn't wait
                async with contextlib.nullcontext() if record.priority else self._search_lock:
                    await self._set(run_id, state=InfographicState.SEARCHING.value, done=0, total=0, found=0)
                    if given:
                        args = [sys.executable, "-m", "src.infographics.main", "--subjects", str(docx), "--output-dir", str(scenario_dir)]
                    else:
                        args = [sys.executable, "-m", "src.infographics.main", str(docx), "--output-dir", str(scenario_dir), "--categories", ",".join(record.categories)]
                    if record.one_per_person and not given:
                        args.append("--one-per-person")
                    await self._stage(run_id, "search", args, PROJECT_ROOT, log_path)

            raw_subjects = json.loads(scenario_json.read_text(encoding="utf-8"))
            entries = _entries(scenario_json)
            if raw_subjects and not entries:
                scenario_json.unlink(missing_ok=True)
                raise StageError(f"0 of {len(raw_subjects)} detected subjects got an image — see {log_path}")
            stored = {e["id"]: e for e in (await self.run(run_id)).entries}
            for entry in entries:
                previous = stored.get(entry["id"], {})
                entry["image_key"] = previous.get("image_key")
                entry["video_key"] = previous.get("video_key")
                if entry["image_key"] is None:
                    entry["image_key"] = _key(run_id, f"images/{entry['image_file']}")
                    await self._objects.upload(scenario_dir / entry["image_file"], entry["image_key"])
            await self._set(run_id, state=InfographicState.RENDERING.value, entries=entries, done=0, total=len(entries))

            plan = {
                "imagesDir": str(scenario_dir),
                "concurrency": self._render_concurrency(),
                "items": [
                    {"image": e["image_file"], "props": {"name": e["name"], "years": e["years"]}, "output": str(videos_dir / f"{e['id']}.mp4")}
                    for e in entries
                    if e["video_key"] is None
                ],
            }
            plan_path = work / "plan.json"
            plan_path.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
            if plan["items"] and self.gpu.available():
                await self._render_on_gpu(run_id, plan, scenario_dir, entries, videos_dir, log_path)
                plan["items"] = [i for i in plan["items"] if not self._has_video(entries, Path(i["output"]))]
                plan_path.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
            if plan["items"]:
                self._rendering += 1
                try:
                    await self._stage(run_id, "render", ["node", str(self._renderer_dir / "render.mjs"), str(plan_path)], self._renderer_dir, log_path, entries, videos_dir)
                finally:
                    self._rendering -= 1
            await self._upload_videos(run_id, entries, videos_dir)

            missing = sum(1 for e in entries if e["video_key"] is None)
            if missing:
                raise StageError(f"{missing} of {len(entries)} cards failed to render — see {log_path}")
            await self._set(run_id, state=InfographicState.DONE.value, done=len(entries), finished_at=utcnow())
            shutil.rmtree(work, ignore_errors=True)
            logger.success(f"[infographics] run {run_id}: {len(entries)} cards")
        except asyncio.CancelledError:
            if self._stopping:
                await self._set(run_id, state=InfographicState.QUEUED.value, error=None, finished_at=None)
            raise
        except Exception as e:
            if self._stopping:
                await self._set(run_id, state=InfographicState.QUEUED.value, error=None, finished_at=None)
                return
            logger.error(f"[infographics] run {run_id} failed: {type(e).__name__}: {e}")
            await self._set(run_id, state=InfographicState.FAILED.value, error=f"{e}", finished_at=utcnow())

    @staticmethod
    def _has_video(entries: list[dict[str, Any]], output: Path) -> bool:
        return any(e["id"] == output.stem and e["video_key"] for e in entries)

    async def _render_on_gpu(
        self,
        run_id: str,
        plan: dict[str, Any],
        images_dir: Path,
        entries: list[dict[str, Any]],
        videos_dir: Path,
        log_path: Path,
    ) -> None:
        """Hand the cards to the GPU worker and move its clips to the store as they arrive. Returns when the job is
        done, failed or cancelled; what is still missing the caller renders on the server."""
        items = [{"image": i["image"], "props": i["props"], "output": Path(i["output"]).name} for i in plan["items"]]
        job = self.gpu.enqueue(run_id, images_dir, videos_dir, items)
        started = time.monotonic()
        with log_path.open("ab") as log:
            log.write(f"=== render on the GPU worker: job {job.id}, {len(items)} cards\n".encode())
        try:
            while True:
                await asyncio.sleep(POLL_SECONDS)
                await self._upload_videos(run_id, entries, videos_dir)
                self.gpu.expire()
                if job.status in ("done", "failed", "cancelled"):
                    break
                if job.status == "pending" and (not self.gpu.available() or time.monotonic() - started > self._gpu_claim_wait):
                    self.gpu.cancel(job.id)
                    break
        finally:
            if job.status in ("pending", "running"):
                self.gpu.cancel(job.id)
        await self._upload_videos(run_id, entries, videos_dir)
        left = sum(1 for i in items if not self._has_video(entries, videos_dir / i["output"]))
        note = f"{job.status}" + (f" ({job.error})" if job.error else "") + (f", {left} cards left to the server" if left else "")
        with log_path.open("ab") as log:
            log.write(f"=== GPU worker {job.worker_id or '—'}: {note}, {time.monotonic() - started:.0f} s\n".encode())
        logger.info(f"[infographics] run {run_id} GPU job {job.id}: {note}")

    def _render_concurrency(self) -> int | None:
        """Chrome tabs of a render about to start: RENDER_CONCURRENCY, else Remotion's default (half the CPU threads)
        shared with the renders already going — two renders don't take twice the machine."""
        if self._concurrency is not None or self._parallel == 1:
            return self._concurrency
        return max(1, round((os.cpu_count() or 2) / 2 / (self._rendering + 1)))

    async def _stage(
        self,
        run_id: str,
        stage: str,
        args: list[str],
        cwd: Path,
        log_path: Path,
        entries: list[dict[str, Any]] | None = None,
        videos_dir: Path | None = None,
    ) -> None:
        """Run one stage, mirroring its PROGRESS lines (and, while rendering, finished clips) into the run."""
        with log_path.open("ab") as log:
            log.write(f"=== {stage}: {' '.join(args)}\n".encode())
            log.flush()
            process = await asyncio.create_subprocess_exec(
                *args,
                cwd=cwd,
                stdout=log,
                stderr=asyncio.subprocess.STDOUT,
                start_new_session=(sys.platform != "win32"),
            )
            try:
                while True:
                    try:
                        code = await asyncio.wait_for(process.wait(), POLL_SECONDS)
                        break
                    except TimeoutError:
                        await self._progress(run_id, log_path)
                        if entries is not None and videos_dir is not None:
                            await self._upload_videos(run_id, entries, videos_dir)
            except asyncio.CancelledError:
                try:
                    process.terminate()
                except ProcessLookupError:
                    pass
                await process.wait()
                raise
        await self._progress(run_id, log_path)
        if self._stopping or code in (-15, -2):
            logger.info(f"[infographics] run {run_id} {stage} stage interrupted by signal ({code}), will resume on restart")
            raise asyncio.CancelledError
        if code != 0:
            raise StageError(f"{stage} stage exited with code {code} — see {log_path}")

    async def _progress(self, run_id: str, log_path: Path) -> None:
        try:
            with log_path.open("rb") as log:
                log.seek(0, 2)
                log.seek(max(0, log.tell() - 65536))
                tail = log.read().decode("utf-8", errors="replace")
        except OSError:
            return
        matches = _PROGRESS.findall(tail)
        if not matches:
            return
        stage, done, total, found = matches[-1]
        # render progress is counted from uploaded clips (see _upload_videos)
        if stage == "images":
            await self._set(run_id, done=int(done), total=int(total), found=int(found or 0))

    async def _upload_videos(self, run_id: str, entries: list[dict[str, Any]], videos_dir: Path) -> None:
        """Move finished clips to the store; the run's entries and `done` follow."""
        changed = False
        for entry in entries:
            path = videos_dir / f"{entry['id']}.mp4"
            if entry["video_key"] is None and path.exists():
                key = _key(run_id, f"videos/{entry['id']}.mp4")
                await self._objects.upload(path, key)
                entry["video_key"] = key
                path.unlink(missing_ok=True)
                changed = True
        if changed:
            await self._set(run_id, entries=entries, done=sum(1 for e in entries if e["video_key"]))
