"""Card renders on the GPU worker (render-pc, 15.12).

The server's CPU was busy at 100 % with the card renders (two runs side by side, 16 Chrome tabs) while render-pc
idled: its worker already renders reels (fl-reel) and infographics (fl-montage) and now takes cards too. A run whose
render is about to start puts a job here when a worker with `cards` in its heartbeat is online; the worker claims it,
downloads the card images, renders with its copy of `renderer/` and uploads every clip into the run's `videos/` —
`InfographicsService._upload_videos` moves them to the store as usual. A job the worker never claimed, a worker gone
quiet (no progress within the lease) or a failed job leaves the missing cards to the server's own render.

The queue lives in memory: the API restarts its runs from scratch (finished clips are in the store), so a lost job
is simply put again.
"""

import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

WORKER_OFFLINE_SEC = 60.0
LEASE_SEC = 180.0
CAPABILITY = "cards"


class GpuJobGone(LookupError):
    """The job is unknown, finished, cancelled or held by another worker — the worker stops (HTTP 409)."""


def _safe_name(name: str) -> str:
    clean = PurePosixPath(str(name).replace("\\", "/")).name
    if not clean or clean in (".", "..") or clean != str(name):
        raise ValueError(f"bad file name: {name!r}")
    return clean


@dataclass
class CardsJob:
    id: str
    run_id: str
    images_dir: Path
    videos_dir: Path
    items: list[dict[str, Any]]
    status: str = "pending"  # pending → running → done | failed | cancelled
    created: float = field(default_factory=time.time)
    worker_id: str | None = None
    claimed: float | None = None
    lease_until: float = 0.0
    done: int = 0
    error: str | None = None

    @property
    def outputs(self) -> set[str]:
        return {item["output"] for item in self.items}

    @property
    def images(self) -> set[str]:
        return {item["image"] for item in self.items}

    def view(self) -> dict[str, Any]:
        return {"id": self.id, "kind": CAPABILITY, "run_id": self.run_id, "items": self.items}


class CardsGpu:
    """Workers' heartbeats and the card jobs (one asyncio loop — no locks)."""

    def __init__(self, *, enabled: bool = True, min_free_gb: float = 15.0) -> None:
        self.enabled = enabled
        self.min_free_gb = min_free_gb
        self.workers: dict[str, dict[str, Any]] = {}
        self.jobs: dict[str, CardsJob] = {}

    def heartbeat(self, payload: dict[str, Any]) -> dict[str, Any]:
        wid = str(payload.get("worker_id") or "render-pc")[:64]
        self.workers[wid] = {**payload, "worker_id": wid, "last_seen": time.time()}
        self.expire()
        return self.workers[wid]

    def _eligible(self, worker: dict[str, Any], now: float) -> bool:
        return (
            now - float(worker.get("last_seen") or 0) <= WORKER_OFFLINE_SEC
            and CAPABILITY in (worker.get("capabilities") or [])
            and not worker.get("paused")
            and float(worker.get("free_gb") or 0) >= self.min_free_gb
        )

    def available(self) -> bool:
        """A worker that can take cards is online now."""
        now = time.time()
        return self.enabled and any(self._eligible(w, now) for w in self.workers.values())

    def enqueue(self, run_id: str, images_dir: Path, videos_dir: Path, items: list[dict[str, Any]]) -> CardsJob:
        """items: {image — a file name in images_dir, props, output — the clip's file name in videos_dir}."""
        for item in items:
            _safe_name(item["image"]), _safe_name(item["output"])
        job = CardsJob(id=f"cards-{int(time.time())}-{uuid.uuid4().hex[:6]}", run_id=run_id,
                       images_dir=Path(images_dir).resolve(), videos_dir=Path(videos_dir).resolve(), items=list(items))
        self.jobs[job.id] = job
        return job

    def expire(self) -> None:
        """A running job whose worker went quiet fails (the run renders the rest itself); finished jobs are forgotten
        after an hour."""
        now = time.time()
        for job in list(self.jobs.values()):
            if job.status == "running" and now > job.lease_until:
                job.status, job.error = "failed", "the GPU worker stopped answering (lease expired)"
            elif job.status in ("done", "failed", "cancelled") and now - (job.claimed or job.created) > 3600:
                del self.jobs[job.id]

    def claim(self, worker_id: str, free_gb: float = 0.0) -> CardsJob | None:
        self.expire()
        worker = self.workers.setdefault(worker_id, {"worker_id": worker_id, "capabilities": [CAPABILITY]})
        worker.update(last_seen=time.time(), free_gb=free_gb)
        if not self.enabled or free_gb < self.min_free_gb:
            return None
        pending = sorted((j for j in self.jobs.values() if j.status == "pending"), key=lambda j: j.created)
        if not pending:
            return None
        job = pending[0]
        job.status, job.worker_id, job.claimed = "running", worker_id, time.time()
        job.lease_until = job.claimed + LEASE_SEC
        return job

    def _held(self, jid: str, worker_id: str) -> CardsJob:
        self.expire()
        job = self.jobs.get(jid)
        if job is None or job.status != "running" or job.worker_id != worker_id:
            raise GpuJobGone(jid)
        return job

    def progress(self, jid: str, worker_id: str, done: int | None = None) -> None:
        job = self._held(jid, worker_id)
        job.lease_until = time.time() + LEASE_SEC
        if done is not None:
            job.done = max(job.done, int(done))

    def image(self, jid: str, worker_id: str, name: str) -> Path:
        job = self._held(jid, worker_id)
        if name not in job.images:
            raise GpuJobGone(jid)
        path = job.images_dir / _safe_name(name)
        if not path.is_file():
            raise FileNotFoundError(name)
        return path

    def upload_path(self, jid: str, worker_id: str, name: str) -> Path:
        """Where an uploaded clip goes: `<videos_dir>/<name>` — only the job's own outputs."""
        job = self._held(jid, worker_id)
        if name not in job.outputs:
            raise GpuJobGone(jid)
        job.lease_until = time.time() + LEASE_SEC
        job.videos_dir.mkdir(parents=True, exist_ok=True)
        return job.videos_dir / _safe_name(name)

    def finish(self, jid: str, worker_id: str, error: str | None = None) -> None:
        job = self._held(jid, worker_id)
        job.status, job.error = ("failed", error[:900]) if error else ("done", None)

    def cancel(self, jid: str) -> None:
        job = self.jobs.get(jid)
        if job is not None and job.status in ("pending", "running"):
            job.status = "cancelled"

    def status(self) -> dict[str, Any]:
        self.expire()
        now = time.time()
        return {
            "enabled": self.enabled,
            "available": self.available(),
            "workers": [{**w, "age_sec": round(now - float(w.get("last_seen") or 0), 1), "eligible": self._eligible(w, now)}
                        for w in self.workers.values()],
            "jobs": [{"id": j.id, "run_id": j.run_id, "status": j.status, "worker_id": j.worker_id, "items": len(j.items),
                      "done": j.done, "error": j.error} for j in self.jobs.values()],
        }
