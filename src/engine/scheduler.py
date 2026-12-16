"""Batch scheduler: one worker per session pulling image and video jobs from two shared queues."""

import asyncio
import collections
import math
import random
import shutil
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger

from src.core.errors import (
    ConsecutiveFailuresError,
    DiskFullError,
    GenerationFilteredError,
    GenerationTimedOutError,
    ImageQuotaError,
    InputImageRejectedError,
    IpProhibitedError,
    RateLimitError,
    VideoAccessDeniedError,
)
from src.engine.session import FATAL_ERRORS, AccountSession, SubmittedVideo

INTER_GENERATION_PAUSE = (0.0, 0.5)

# Error-rate guard: this many errors per minute across all workers pauses everyone.
ERROR_RATE_THRESHOLD = 30
ERROR_RATE_WINDOW = 60.0
GLOBAL_COOLDOWN = (120.0, 300.0)

BACKOFF_BASE = 7.0  # 7s → 14s → 28s → … capped
BACKOFF_MAX = 60.0
IP_BACKOFF_BASE = 600.0  # IP_PROHIBITED: 10m → 20m → … capped at 4h
IP_BACKOFF_MAX = 14400.0

# An idle worker re-checks the queues and its account's pauses this often.
PICK_POLL_INTERVAL = 5.0
# Single-account workers sleep through temporary cooldowns up to this long instead of dying for the rest of the pass.
MAX_WORKER_COOLDOWN_SLEEP = 1800.0
# Maximum time to drain leftover inflight video polls after all workers exit.
INFLIGHT_DRAIN_TIMEOUT = 420.0
# How long an idle worker keeps waiting for re-queued work before it gives up.
QUEUE_DRAIN_TIMEOUT = IP_BACKOFF_MAX + 60.0
# No item settled and no image made for this long → cancel the workers (the runner starts a new pass).
WATCHDOG_STALL_TIMEOUT = 600.0
# A row the server times out on this many times is skipped for good: each attempt costs
# ~5 minutes and the same prompt/image fails on every account.
ITEM_TIMEOUT_SKIP_AFTER = 2
# PUBLIC_ERROR_IP_INPUT_IMAGE: a generated source image is replaced this many times before the row is skipped.
IMAGE_REGENERATIONS = 1

MIN_FREE_BYTES = 1024 ** 3

ChangeCallback = Callable[[], Awaitable[None]]


@dataclass
class WorkItem:
    """One row of a batch.

    - text-to-video: `video_prompt` only;
    - image only: `image_prompt` + `image_path` (the result);
    - image-to-video: `video_prompt` + `image_path`, and `image_prompt` when the source
      image has to be generated first (otherwise `image_path` is a ready/static picture).
    """

    index: int
    name: str
    video_prompt: str | None = None
    image_prompt: str | None = None
    image_path: Path | None = None
    end_image_path: Path | None = None
    retries: int = 0

    @property
    def needs_image(self) -> bool:
        return self.image_prompt is not None and self.image_path is not None and not self.image_path.exists()


@dataclass
class BatchOptions:
    output_dir: Path
    video_model_key: str | None = None
    aspect_ratio: str | None = None
    image_model: str | None = None
    reference_image: Path | None = None
    reference_images: list[Path] = field(default_factory=list)
    max_retries: int = 5
    max_active_browsers: int = 0
    video_first: frozenset[str] = frozenset()
    image_help_wait: float = 60.0

    def __post_init__(self) -> None:
        merged: list[Path] = []
        if self.reference_image is not None:
            merged.append(self.reference_image)
        for p in self.reference_images:
            if p not in merged:
                merged.append(p)
        self.reference_images = merged
        self.reference_image = merged[0] if merged else None


@dataclass
class BatchStats:
    done: int = 0
    skipped: int = 0
    failed: int = 0
    images_done: int = 0

    @property
    def progress(self) -> int:
        return self.done + self.skipped + self.failed + self.images_done


@dataclass
class _BatchState:
    pending: set[int]
    video_queue: asyncio.Queue[WorkItem] = field(default_factory=asyncio.Queue)
    image_queue: asyncio.Queue[WorkItem] = field(default_factory=asyncio.Queue)
    stats: BatchStats = field(default_factory=BatchStats)
    fatal: BaseException | None = None
    timeouts: dict[int, int] = field(default_factory=dict)
    image_regenerations: dict[int, int] = field(default_factory=dict)
    inflight: set[asyncio.Task] = field(default_factory=set)
    deadline: float = 0.0
    watchdog_fired: bool = False


@dataclass
class _Worker:
    session: AccountSession
    fails: int = 0

    @property
    def name(self) -> str:
        return self.session.name


def check_disk_space(path: Path) -> None:
    """Refuse to start a batch when the output disk is (nearly) full."""
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    if free < MIN_FREE_BYTES:
        raise DiskFullError(f"Only {free // 1024 ** 2} MB free on the output disk — free some space and run again")


def mark_skip(output_dir: Path, name: str, reason: str) -> None:
    """Write a .skip marker so later passes stop re-running a permanently failing item."""
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / f"{name}.skip").write_text(reason)
    except OSError as e:
        logger.warning(f"Could not write skip marker for {name}: {e}")


def scaled_poll_pause(accounts: int) -> tuple[float, float]:
    """Producer pause while a poll is in flight, shrinking with sqrt(accounts): n=1 → 8-11s, n≥4 → 3-5.5s."""
    factor = math.sqrt(max(1, accounts))
    return max(3.0, 8.0 / factor), max(5.0, 11.0 / factor)


def _backoff(fails: int) -> float:
    return min(BACKOFF_BASE * 2 ** (fails - 1) + random.uniform(-2.0, 2.0), BACKOFF_MAX)


def _ip_backoff(fails: int) -> float:
    return min(IP_BACKOFF_BASE * 2 ** (fails - 1) + random.uniform(-30.0, 30.0), IP_BACKOFF_MAX)


class _ErrorRateTracker:
    """Sliding-window error counter shared across all workers."""

    def __init__(self, window: float = ERROR_RATE_WINDOW) -> None:
        self._window = window
        self._timestamps: collections.deque[float] = collections.deque()

    def record(self) -> int:
        now = time.monotonic()
        self._timestamps.append(now)
        while self._timestamps and self._timestamps[0] < now - self._window:
            self._timestamps.popleft()
        return len(self._timestamps)


class BatchScheduler:
    """
    Runs one worker per session against two shared queues (images, videos).

    A worker takes a video whose source image is ready if its account may make videos,
    otherwise an image if it may make images: an account without video access feeds the
    image queue only, an account on image quota takes videos only, and a finished image
    moves its row to the video queue for any worker. Video polling runs in the background
    so a worker submits the next request right away. Failed items go back to the queue
    (up to `max_retries`) so another account can take them.

    With one multi-account session this is the sequential strategy: the single worker
    rotates accounts instead of handing work to other workers.

    Accounts in `video_first` (Ultra) leave the images to the others: such an account takes an
    image (when it has no ready video) only if no other working account can make images, or if it
    has waited for ready videos `image_help_wait` seconds in total over the last five such periods
    and the image queue is longer than the image accounts' number — the image accounts fall behind.
    Not in pooled mode (an idle account there would hold a browser slot).
    """

    def __init__(self, sessions: list[AccountSession], options: BatchOptions, on_change: ChangeCallback | None = None) -> None:
        if not sessions:
            raise ValueError("At least one session required")
        self._sessions = sessions
        self._options = options
        self._on_change = on_change
        self._errors = _ErrorRateTracker()
        self._cooldown_until = 0.0
        self.start_errors: dict[str, str] = {}  # worker → why its browser session did not start
        self._alive: set[int] = set()  # id() of sessions whose worker still runs
        self._idle_since: dict[int, float] = {}  # video-first session → since when it waits for a ready video
        self._idle: dict[int, collections.deque[tuple[float, float]]] = {}  # its past waits (start, end)

    async def run(self, items: list[WorkItem]) -> BatchStats:
        """Process the items; returns when every item settled, the workers gave up, or the watchdog fired."""
        out = self._options.output_dir
        out.mkdir(parents=True, exist_ok=True)
        check_disk_space(out)
        state = _BatchState(pending={item.index for item in items})
        state.deadline = asyncio.get_running_loop().time() + QUEUE_DRAIN_TIMEOUT
        for item in items:
            if item.needs_image:
                state.image_queue.put_nowait(item)
            elif item.video_prompt is not None:
                state.video_queue.put_nowait(item)
            else:
                state.pending.discard(item.index)

        effective_browsers = (
            min(self._options.max_active_browsers, max(1, len(items)))
            if self._options.max_active_browsers > 0
            else 0
        )
        slot_sem = asyncio.Semaphore(effective_browsers) if effective_browsers > 0 else None
        self._alive = {id(session) for session in self._sessions}
        for session in self._sessions:
            session.job_image_model = self._options.image_model
        workers = [
            asyncio.create_task(
                self._tracked(session, self._worker(_Worker(session), state, slot_sem, effective_browsers)),
                name=f"worker_{session.name}",
            )
            for session in self._sessions
        ]
        watchdog = asyncio.create_task(self._watchdog(workers, state))
        try:
            await asyncio.gather(*workers, return_exceptions=True)
            if state.inflight and not state.watchdog_fired:
                try:
                    await asyncio.wait_for(
                        asyncio.gather(*list(state.inflight), return_exceptions=True),
                        timeout=INFLIGHT_DRAIN_TIMEOUT,
                    )
                except asyncio.TimeoutError:
                    logger.error(
                        f"Watchdog/drain: {len(state.inflight)} inflight video poll(s) stuck for "
                        f"{INFLIGHT_DRAIN_TIMEOUT:.0f}s — cancelling"
                    )
        finally:
            watchdog.cancel()
            for task in [*workers, *state.inflight]:
                task.cancel()

        s = state.stats
        logger.info(f"Batch pass done: {s.done} done, {s.images_done} images, {s.skipped} skipped, {s.failed} failed, {len(state.pending)} unsettled")
        if state.fatal is not None:
            raise state.fatal
        return s

    # ── worker ────────────────────────────────────────────────────────────

    async def _tracked(self, session: AccountSession, work: Any) -> None:
        try:
            await work
        finally:
            self._alive.discard(id(session))

    def _video_first(self, session: AccountSession, pooled: bool) -> bool:
        return not pooled and len(self._sessions) > 1 and session.name in self._options.video_first

    def _waited(self, session: AccountSession, now: float) -> float:
        """Seconds the session waited for ready videos within the last 5 × image_help_wait."""
        start = now - 5 * self._options.image_help_wait
        total = sum(max(0.0, b - max(a, start)) for a, b in self._idle.get(id(session), ()))
        since = self._idle_since.get(id(session))
        return total + (now - max(since, start) if since is not None else 0.0)

    def _busy(self, session: AccountSession) -> None:
        now = asyncio.get_running_loop().time()
        since = self._idle_since.pop(id(session), None)
        if since is None:
            return
        waits = self._idle.setdefault(id(session), collections.deque())
        waits.append((since, now))
        while waits and waits[0][1] < now - 5 * self._options.image_help_wait:
            waits.popleft()

    def _may_help_images(self, session: AccountSession, state: _BatchState) -> bool:
        """A video-first account may take an image: nobody else can, or the image accounts fall behind."""
        helpers = [
            s for s in self._sessions
            if s is not session and id(s) in self._alive and s.name not in self._options.video_first and s.can_make_images()
        ]
        if not helpers:
            return True
        now = asyncio.get_running_loop().time()
        return self._waited(session, now) >= self._options.image_help_wait and state.image_queue.qsize() > len(helpers)

    @staticmethod
    @asynccontextmanager
    async def _slot(slot_sem: asyncio.Semaphore | None) -> AsyncIterator[None]:
        if slot_sem is None:
            yield
            return
        async with slot_sem:
            yield

    async def _worker(
        self,
        w: _Worker,
        state: _BatchState,
        slot_sem: asyncio.Semaphore | None = None,
        effective_browsers: int = 0,
    ) -> None:
        session = w.session
        cap = effective_browsers or self._options.max_active_browsers
        pooled = slot_sem is not None and len(self._sessions) > cap

        while state.fatal is None and state.pending:
            if not session.can_rotate and not self._has_work_for(session, state):
                rem = getattr(session, "cooldown_remaining", 0.0)
                if 0 < rem <= MAX_WORKER_COOLDOWN_SLEEP:
                    logger.info(f"[{w.name}] waiting {rem / 60:.1f}m for temporary cooldown before acquiring browser")
                    await self._sleep_until_ready_or_done(session, state, rem + 2.0)
                elif pooled and (session.can_make_videos() or session.can_make_images()):
                    # Account can work one queue (e.g. videos), wait until items arrive in it without holding a browser slot
                    await asyncio.sleep(PICK_POLL_INTERVAL)
                    continue
                if not state.pending or state.fatal is not None:
                    return
                if not self._has_work_for(session, state):
                    if pooled and (session.can_make_videos() or session.can_make_images()):
                        continue
                    logger.warning(f"[{w.name}] skipped — the account cannot do any of the queued work (cooldown or no model access)")
                    return

            async with self._slot(slot_sem):
                if state.fatal is not None or not state.pending:
                    return
                if not session.can_rotate and not self._has_work_for(session, state):
                    continue
                try:
                    await session.ensure_started()
                except FATAL_ERRORS as e:
                    state.fatal = e
                    return
                except Exception as e:
                    self.start_errors[w.name] = f"{type(e).__name__}: {e}"
                    logger.error(f"[{w.name}] could not start: {type(e).__name__}: {e} — worker exits")
                    await session.close(stop_browser=True)
                    return

                try:
                    idle_rotations = 0
                    while state.fatal is None:
                        await self._wait_global_cooldown(w.name)
                        picked = await self._pick(session, state, pooled=pooled)
                        if picked is None:
                            if session.can_rotate and self._stuck(session, state) and idle_rotations < session.account_count:
                                idle_rotations += 1
                                logger.warning(f"[{w.name}] cannot do any queued work — rotating")
                                try:
                                    await session.rotate()
                                except FATAL_ERRORS as e:
                                    state.fatal = e
                                except Exception as e:
                                    logger.error(f"[{w.name}] rotation failed: {type(e).__name__}: {e}")
                                    break
                                continue
                            break
                        idle_rotations = 0
                        kind, item = picked

                        if item.retries > self._options.max_retries:
                            logger.warning(f"[{w.name}] {item.name} exceeded max retries ({self._options.max_retries}), skipping")
                            await self._settle(state, item, "failed", skip_reason=f"Max retries exceeded ({self._options.max_retries})")
                            continue

                        if not getattr(session, "is_running", True):
                            await session.ensure_started()

                        if kind == "image":
                            stop = await self._run_image(w, state, item)
                        else:
                            stop = await self._run_video(w, state, item)
                        if stop:
                            break
                finally:
                    if pooled or session.on_cooldown or not (session.can_make_videos() or session.can_make_images()):
                        await session.close(stop_browser=True)

            if session.can_rotate or state.fatal is not None or not state.pending:
                return
            rem = getattr(session, "cooldown_remaining", 0.0)
            if 0 < rem <= MAX_WORKER_COOLDOWN_SLEEP:
                continue
            if pooled and (session.can_make_videos() or session.can_make_images()):
                continue
            return

    def _has_work_for(self, session: AccountSession, state: _BatchState) -> bool:
        return (session.can_make_videos() and not state.video_queue.empty()) or (
            session.can_make_images() and not state.image_queue.empty()
        )

    def _stuck(self, session: AccountSession, state: _BatchState) -> bool:
        """Work is queued, but none of it can be done by the session's current account."""
        queued = not state.video_queue.empty() or not state.image_queue.empty()
        return bool(state.pending) and queued and not self._has_work_for(session, state)

    async def _pick(self, session: AccountSession, state: _BatchState, pooled: bool = False) -> tuple[str, WorkItem] | None:
        """Next job for the session: a ready video first, otherwise an image.

        Returns None when the batch is settled, the drain timeout passed, or the account
        can do neither kind of job (or yields its pooled browser slot to another account).
        """
        video_first = self._video_first(session, pooled)
        while True:
            videos_ok = session.can_make_videos()
            images_ok = session.can_make_images()
            if videos_ok:
                try:
                    item = state.video_queue.get_nowait()
                    self._busy(session)
                    return "video", item
                except asyncio.QueueEmpty:
                    if video_first:
                        self._idle_since.setdefault(id(session), asyncio.get_running_loop().time())
            if images_ok and (not video_first or not videos_ok or self._may_help_images(session, state)):
                try:
                    item = state.image_queue.get_nowait()
                    self._busy(session)
                    return "image", item
                except asyncio.QueueEmpty:
                    pass
            if not state.pending or asyncio.get_running_loop().time() > state.deadline:
                return None
            if not videos_ok and not images_ok:
                return None
            if pooled and self._stuck(session, state):
                # Yield browser slot so a standby account that CAN work the non-empty queue takes over
                return None
            queue, kind = (state.video_queue, "video") if videos_ok else (state.image_queue, "image")
            try:
                item = await asyncio.wait_for(queue.get(), timeout=PICK_POLL_INTERVAL)
                self._busy(session)
                return kind, item
            except asyncio.TimeoutError:
                if pooled and not state.pending:
                    return None
                continue

    async def _run_image(self, w: _Worker, state: _BatchState, item: WorkItem) -> bool:
        """Make the item's image. Returns True when the worker should stop."""
        try:
            extra_img: dict[str, object] = {}
            if self._options.reference_images:
                extra_img["references"] = self._options.reference_images
            if self._options.aspect_ratio is not None:
                extra_img["aspect_ratio"] = self._options.aspect_ratio
            await w.session.make_image(
                item.index,
                item.image_prompt,
                item.image_path,
                reference=self._options.reference_image,
                **extra_img,
            )
        except ImageQuotaError:
            logger.warning(f"[{w.name}/img] image quota — this account switches to videos, {item.name} re-queued")
            state.image_queue.put_nowait(item)
            return False
        except GenerationFilteredError as e:
            logger.warning(f"[{w.name}/img] Filtered (permanent skip): {item.name}")
            await self._settle(state, item, "skipped", skip_reason=str(e))
            return False
        except (ConsecutiveFailuresError, RateLimitError, IpProhibitedError) as e:
            return await self._requeue_after_failure(w, state, item, state.image_queue, e)
        except Exception as e:
            return await self._requeue_after_error(w, state, item, state.image_queue, e)

        w.fails = 0
        state.stats.images_done += 1
        logger.bind(event_type="success", account=w.name).success(f"[{w.name}/img] Saved: {item.image_path}")
        if item.video_prompt is None:
            await self._settle(state, item, "done")
        else:
            state.video_queue.put_nowait(item)
            await self._notify()
        return False

    async def _run_video(self, w: _Worker, state: _BatchState, item: WorkItem) -> bool:
        """Submit the item's video and poll it in the background. Returns True when the worker should stop."""
        if item.image_path is not None and not item.image_path.exists():
            if item.image_prompt is not None:
                state.image_queue.put_nowait(item)
            else:
                await self._settle(state, item, "failed", skip_reason=f"source image missing: {item.image_path}")
            return False
        if item.end_image_path is not None and not item.end_image_path.exists():
            await self._settle(state, item, "failed", skip_reason=f"end image missing: {item.end_image_path}")
            return False
        try:
            extra_vid: dict[str, object] = {}
            if item.end_image_path is not None:
                extra_vid["end_image"] = item.end_image_path
            elif self._options.reference_images:
                extra_vid["extra_references"] = self._options.reference_images[:2]
            if self._options.aspect_ratio is not None:
                extra_vid["aspect_ratio"] = self._options.aspect_ratio
            submitted = await w.session.submit_video(
                item.index,
                item.video_prompt,
                image=item.image_path,
                model_key=self._options.video_model_key,
                **extra_vid,
            )
        except GenerationFilteredError as e:
            logger.warning(f"[{w.name}/video] Filtered (permanent skip): {item.name}")
            await self._settle(state, item, "skipped", skip_reason=str(e))
            return False
        except VideoAccessDeniedError as e:
            logger.warning(f"[{w.name}/video] {e} — {item.name} re-queued for an account with access")
            state.video_queue.put_nowait(item)
            return False
        except (ConsecutiveFailuresError, RateLimitError, IpProhibitedError) as e:
            return await self._requeue_after_failure(w, state, item, state.video_queue, e)
        except Exception as e:
            return await self._requeue_after_error(w, state, item, state.video_queue, e)

        w.fails = 0
        task = asyncio.create_task(self._finish_video(w, state, item, submitted), name=f"poll_{item.name}")
        state.inflight.add(task)
        task.add_done_callback(state.inflight.discard)
        pause = random.uniform(*INTER_GENERATION_PAUSE)
        if pause > 0:
            await asyncio.sleep(pause)
        return False

    async def _finish_video(self, w: _Worker, state: _BatchState, item: WorkItem, submitted: SubmittedVideo) -> None:
        try:
            path = await w.session.finish_video(item.index, submitted)
            final_path = self._options.output_dir / f"{item.name}.mp4"
            path.replace(final_path)
            logger.bind(event_type="success", account=w.name).success(f"[{w.name}/video] Saved: {final_path}")
            await self._settle(state, item, "done")
        except InputImageRejectedError as e:
            regenerated = state.image_regenerations.get(item.index, 0)
            if item.image_prompt is not None and item.image_path is not None and regenerated < IMAGE_REGENERATIONS:
                state.image_regenerations[item.index] = regenerated + 1
                item.image_path.unlink(missing_ok=True)
                logger.warning(f"[{w.name}/video] {item.name}: source image rejected (intellectual property) — generating a new image")
                state.image_queue.put_nowait(item)
            else:
                logger.warning(f"[{w.name}/video] {item.name}: source image rejected (intellectual property) — permanent skip")
                await self._settle(state, item, "skipped", skip_reason=str(e))
        except GenerationFilteredError as e:
            logger.warning(f"[{w.name}/video] Filtered (permanent skip): {item.name}")
            await self._settle(state, item, "skipped", skip_reason=str(e))
        except GenerationTimedOutError as e:
            timeouts = state.timeouts.get(item.index, 0) + 1
            state.timeouts[item.index] = timeouts
            if timeouts >= ITEM_TIMEOUT_SKIP_AFTER:
                logger.warning(f"[{w.name}/video] {item.name} timed out on the server {timeouts}x — permanent skip")
                await self._settle(state, item, "skipped", skip_reason=f"server TIMED_OUT {timeouts}x: {e}")
            else:
                logger.warning(f"[{w.name}/video] {item.name} timed out on the server ({timeouts}/{ITEM_TIMEOUT_SKIP_AFTER}) — re-queuing")
                item.retries += 1
                state.video_queue.put_nowait(item)
        except IpProhibitedError:
            logger.warning(f"[{w.name}/video] IP_PROHIBITED on {item.name} while polling — re-queuing")
            item.retries += 1
            state.video_queue.put_nowait(item)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            if isinstance(e, FATAL_ERRORS):
                state.fatal = e
            logger.error(f"[{w.name}/video] Poll error on {item.name}: {type(e).__name__}: {e}")
            if item.retries < self._options.max_retries:
                await asyncio.sleep(_backoff(item.retries + 1))
                item.retries += 1
                state.video_queue.put_nowait(item)
            else:
                await self._settle(state, item, "failed")

    async def _requeue_after_failure(
        self, w: _Worker, state: _BatchState, item: WorkItem, queue: asyncio.Queue[WorkItem], e: Exception
    ) -> bool:
        """403/429 limit or blocked IP: hand the item to another worker and back off (or stop on cooldown)."""
        w.fails += 1
        self._record_error(w.name)
        item.retries += 1
        queue.put_nowait(item)
        if w.session.on_cooldown and not w.session.can_rotate:
            rem = getattr(w.session, "cooldown_remaining", 0.0)
            if 0 < rem <= MAX_WORKER_COOLDOWN_SLEEP:
                logger.warning(
                    f"[{w.name}] account on temporary cooldown ({rem / 60:.1f}m) — "
                    f"{item.name} re-queued, closing browser until cooldown expires"
                )
            else:
                logger.warning(f"[{w.name}] account on cooldown — {item.name} re-queued, worker exits")
            return True
        delay = _ip_backoff(item.retries) if isinstance(e, IpProhibitedError) else _backoff(w.fails)
        logger.warning(f"[{w.name}] {type(e).__name__} on {item.name} (attempt {item.retries}/{self._options.max_retries}), re-queued, backing off {delay:.0f}s")
        await asyncio.sleep(delay)
        return False

    async def _requeue_after_error(
        self, w: _Worker, state: _BatchState, item: WorkItem, queue: asyncio.Queue[WorkItem], e: Exception
    ) -> bool:
        """Unexpected error: retry the item a few times; fatal errors stop the batch."""
        if isinstance(e, FATAL_ERRORS):
            state.fatal = e
            queue.put_nowait(item)
            return True
        w.fails += 1
        logger.error(f"[{w.name}] Unexpected error on {item.name}: {type(e).__name__}: {e}")
        if item.retries < self._options.max_retries:
            await asyncio.sleep(_backoff(w.fails))
            item.retries += 1
            queue.put_nowait(item)
        else:
            await self._settle(state, item, "failed")
        return False

    # ── bookkeeping ───────────────────────────────────────────────────────

    async def _settle(self, state: _BatchState, item: WorkItem, outcome: str, skip_reason: str | None = None) -> None:
        if item.index not in state.pending:
            return
        state.pending.discard(item.index)
        if outcome == "done":
            state.stats.done += 1
        elif outcome == "skipped":
            state.stats.skipped += 1
        else:
            state.stats.failed += 1
        if skip_reason is not None and state.fatal is None:
            mark_skip(self._options.output_dir, item.name, skip_reason)
        await self._notify()

    async def _notify(self) -> None:
        if self._on_change is None:
            return
        try:
            await self._on_change()
        except Exception as e:
            logger.debug(f"on_change callback failed: {e}")

    def _record_error(self, worker_name: str) -> None:
        """Too many errors per minute across all workers → pause everyone for 2–5 minutes."""
        rate = self._errors.record()
        now = asyncio.get_running_loop().time()
        if rate >= ERROR_RATE_THRESHOLD and self._cooldown_until <= now:
            duration = random.uniform(*GLOBAL_COOLDOWN)
            self._cooldown_until = now + duration
            logger.warning(f"[{worker_name}] Error rate {rate}/min ≥ {ERROR_RATE_THRESHOLD} — global cooldown {duration:.0f}s")

    async def _wait_global_cooldown(self, worker_name: str) -> None:
        wait = self._cooldown_until - asyncio.get_running_loop().time()
        if wait > 0:
            logger.warning(f"[{worker_name}] Global cooldown active — waiting {wait:.0f}s")
            await asyncio.sleep(wait)

    async def _sleep_until_ready_or_done(self, session: AccountSession, state: _BatchState, duration: float) -> None:
        end = asyncio.get_running_loop().time() + duration
        while state.pending and state.fatal is None:
            left = end - asyncio.get_running_loop().time()
            if left <= 0 or not session.on_cooldown:
                return
            await asyncio.sleep(min(PICK_POLL_INTERVAL, left))

    async def _watchdog(self, workers: list[asyncio.Task], state: _BatchState) -> None:
        last = -1
        while True:
            await asyncio.sleep(WATCHDOG_STALL_TIMEOUT)
            if state.stats.progress == last:
                state.watchdog_fired = True
                logger.error(
                    f"Watchdog: no progress for {WATCHDOG_STALL_TIMEOUT:.0f}s ({state.stats}) — "
                    f"cancelling {len(workers)} workers and {len(state.inflight)} inflight polls"
                )
                for task in [*workers, *state.inflight]:
                    task.cancel()
                return
            last = state.stats.progress
