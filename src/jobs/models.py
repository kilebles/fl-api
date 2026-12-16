import re
from datetime import datetime
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, Field, model_validator

from src.core.time import UtcDatetime, utcnow
from src.jobs.modes import MODES, Mode, Strategy

_NAME_RE = re.compile(r"^[\w\-.]+$")


class JobRow(BaseModel):
    """One row of a job; `name` becomes the file name of its results ({name}.mp4 / {name}.jpg)."""

    name: str
    prompt: str | None = Field(default=None, description="Video prompt")
    image_prompt: str | None = Field(default=None, description="Image prompt (img / i2v modes)")


def check_rows(
    mode: Mode,
    rows: list[JobRow],
    avatar: bool,
    static_image: bool,
    duration: int | None = None,
    aspect_ratio: str | None = None,
    end_image: bool = False,
) -> None:
    """Validate rows and input pictures against what the mode needs; raises ValueError."""
    spec = MODES[mode]
    if not rows:
        raise ValueError("job has no rows")
    names = [row.name for row in rows]
    bad = [n for n in names if not _NAME_RE.match(n) or n in (".", "..")]
    if bad:
        raise ValueError(f"row names must be letters, digits, '_', '-', '.': {bad[:5]}")
    if len(set(names)) != len(names):
        raise ValueError("row names must be unique")
    if avatar and not (spec.avatar or spec.optional_avatar):
        raise ValueError(f"mode {mode} does not take an avatar")
    if spec.avatar and not avatar:
        raise ValueError(f"mode {mode} needs an avatar picture")
    if static_image and not spec.static_image:
        raise ValueError(f"mode {mode} does not take a static image")
    if end_image and not spec.end_image:
        raise ValueError(f"mode {mode} does not take an end image")
    if end_image and not static_image:
        raise ValueError(f"mode {mode}: end_image requires static_image (start frame)")
    if spec.requires_frames and not (static_image and end_image):
        raise ValueError(f"mode {mode} requires both static_image (start frame) and end_image (end frame)")
    if duration is not None:
        if not spec.durations:
            raise ValueError(f"mode {mode} does not take a video duration")
        if duration not in spec.durations:
            raise ValueError(f"mode {mode} supports durations {list(spec.durations)}s, got {duration}s")
    if aspect_ratio is not None and aspect_ratio not in spec.aspect_ratios:
        raise ValueError(f"mode {mode} supports aspect ratios {list(spec.aspect_ratios)}, got {aspect_ratio!r}")
    needs_image_prompt = spec.needs_image_prompt and not static_image
    for row in rows:
        if spec.needs_video_prompt and not row.prompt:
            raise ValueError(f"row {row.name}: video prompt is required in mode {mode}")
        if needs_image_prompt and not row.image_prompt:
            raise ValueError(f"row {row.name}: image prompt is required in mode {mode}")


class JobSpec(BaseModel):
    """Everything a run needs, with input pictures as local files."""

    mode: Mode
    rows: list[JobRow]
    output_dir: Path
    strategy: Strategy = Strategy.PARALLEL
    duration: int | None = Field(default=None, description="Video clip duration in seconds (4, 6, 8, or 10)")
    aspect_ratio: str | None = Field(default=None, description="Output aspect ratio ('16:9', '9:16', or '1:1')")
    static_image: Path | None = Field(default=None, description="i2v / fl2v: start frame picture used as the source of every video")
    end_image: Path | None = Field(default=None, description="fl2v / i2v: end frame picture for start+end keyframe interpolation")
    avatar: Path | None = Field(default=None, description="i2i2v: primary reference picture kept in every generated image")
    avatars: list[Path] = Field(default_factory=list, description="Multi-angle avatar reference pictures (ordered, primary first)")
    video_model_key: str | None = Field(default=None, description="Override of the mode's video model")
    image_model: str | None = Field(default=None, max_length=64, pattern=r"^[A-Z][A-Z0-9_]*$", description="Flow image model for this job only (e.g. BELUGA_THINKING_MED — Nano Banana 3); no fallback to the default models")

    @model_validator(mode="after")
    def _check(self) -> "JobSpec":
        merged: list[Path] = []
        if self.avatar is not None:
            merged.append(self.avatar)
        for p in self.avatars:
            if p not in merged:
                merged.append(p)
        self.avatars = merged
        self.avatar = merged[0] if merged else None
        check_rows(
            self.mode,
            self.rows,
            bool(self.avatars),
            self.static_image is not None,
            duration=self.duration,
            aspect_ratio=self.aspect_ratio,
            end_image=self.end_image is not None,
        )
        for path in (
            *self.avatars,
            *([self.static_image] if self.static_image is not None else []),
            *([self.end_image] if self.end_image is not None else []),
        ):
            if not path.is_file():
                raise ValueError(f"file not found: {path}")
        return self


class JobRequest(BaseModel):
    """A job as the API takes it: input pictures are object-store keys returned by an upload."""

    mode: Mode
    rows: list[JobRow]
    title: str | None = Field(default=None, max_length=200)
    project_id: str | None = Field(default=None, max_length=32)
    strategy: Strategy = Strategy.PARALLEL
    duration: int | None = Field(default=None, description="Video clip duration in seconds (4, 6, 8, or 10)")
    aspect_ratio: str | None = Field(default=None, max_length=16, description="Output aspect ratio ('16:9', '9:16', or '1:1')")
    static_image: str | None = Field(default=None, description="i2v / fl2v: key of the start picture used for every video")
    end_image: str | None = Field(default=None, description="fl2v / i2v: key of the end picture for start+end keyframe interpolation")
    avatar: str | None = Field(default=None, description="i2i2v: key of the primary reference picture")
    avatar_keys: list[str] | None = Field(default=None, max_length=8, description="Ordered multi-angle avatar reference keys")
    video_model_key: str | None = Field(default=None, description="Override of the mode's video model")
    image_model: str | None = Field(default=None, max_length=64, pattern=r"^[A-Z][A-Z0-9_]*$", description="Flow image model for this job only (e.g. BELUGA_THINKING_MED — Nano Banana 3); no fallback to the default models")
    queue_at: datetime | None = Field(
        default=None,
        description="Place in the queue as if the job was created at this time (within its lane): fl-reel sends the "
        "reel's creation, so every chunk of an earlier reel — its fallbacks too — runs before a newer reel's",
    )

    @model_validator(mode="after")
    def _check(self) -> "JobRequest":
        keys: list[str] = []
        for k in (*(self.avatar_keys or []), *([self.avatar] if self.avatar else [])):
            if k and k not in keys:
                keys.append(k)
        keys = keys[:8]
        self.avatar_keys = keys or None
        self.avatar = keys[0] if keys else None
        check_rows(
            self.mode,
            self.rows,
            bool(keys),
            self.static_image is not None,
            duration=self.duration,
            aspect_ratio=self.aspect_ratio,
            end_image=self.end_image is not None,
        )
        return self


class JobState(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    WAITING = "waiting"      # every account is paused (quota / no model access); resumes on its own
    DONE = "done"            # every row has a result or was skipped
    STOPPED = "stopped"      # a pass made no progress while accounts were free; rows are left
    FAILED = "failed"        # fatal error (disk full, broken reCAPTCHA page, Dolphin down)
    CANCELLED = "cancelled"

    @property
    def finished(self) -> bool:
        return self in (JobState.DONE, JobState.STOPPED, JobState.FAILED, JobState.CANCELLED)


class JobProgress(BaseModel):
    """Result counts, including those of earlier runs of the same job."""

    total: int
    images_done: int = 0
    videos_done: int = 0
    skipped: int = 0
    remaining: int = 0
    pass_num: int = 0


class JobStatus(BaseModel):
    id: str
    title: str | None = None
    project_id: str | None = None
    mode: Mode
    strategy: Strategy
    duration: int | None = None
    aspect_ratio: str | None = None
    state: JobState = JobState.QUEUED
    progress: JobProgress
    message: str | None = None
    created_at: UtcDatetime = Field(default_factory=utcnow)
    started_at: UtcDatetime | None = None
    finished_at: UtcDatetime | None = None
