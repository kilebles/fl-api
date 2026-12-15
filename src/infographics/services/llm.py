"""JSON answers for the card pipeline: Antigravity CLI by subscription first, the paid Gemini API as a fallback (15.12).

15.12 the prepayment of the Gemini API key ran out (402 «Your prepayment credits are depleted»): from 14:42 UTC every
card run found 0 images and the reels fell back to other shots. The other modules (reels, footage search,
infographics, voice) talk to models through the subscription CLIs; the cards now do too. `agy` (`AGY_PATH` or the
usual places) gets the task in a file in its own folder, the images beside it, and writes the answer to
`answer.json` — the same way fl-montage calls it, with the same safe permissions (no commands, edits only in the
task folder). The CLI missing, not signed in, out of quota or failing → the API (when `GOOGLE_API_KEY` is set).
`INFOGRAPHICS_LLM=api` — the API only, as before.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Protocol, TypeVar

from pydantic import BaseModel

from src.infographics.services.gemini_retry import call_with_retry

logger = logging.getLogger(__name__)

M = TypeVar("M", bound=BaseModel)

AGY_SAFE_SETTINGS = json.dumps({"permissions": {"allow": ["read_url(*)"],
                                                "deny": ["command(*)", "unsandboxed(*)", "execute_url(*)", "mcp(*)"]}})
AGY_TROUBLE_RE = re.compile(
    r"resource[_ ]?exhausted|\b429\b|quota|rate.?limit|usage limit|limit reached|exhausted your|out of credits|"
    r"not (?:logged|signed) in|please (?:log|sign) ?in|sign in to|login required|unauthenticated|unauthori[sz]ed|"
    r"location is not supported|unknown model|model .{0,40}not (?:found|available)",
    re.IGNORECASE,
)


class LLMUnavailable(RuntimeError):
    """This way of asking the model cannot answer now (no CLI, not signed in, quota, no key) — try the next one."""


class JsonAsker(Protocol):
    label: str

    def ask(self, prompt: str, schema: type[M], images: list[Path] | None = None, temperature: float | None = None) -> M: ...


def extract_json(text: str) -> str:
    """The JSON object in a model's answer: as is, without a ```json fence, or the outermost {...}."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", (text or "").strip(), flags=re.S).strip()
    try:
        json.loads(text)
        return text
    except json.JSONDecodeError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        chunk = text[start : end + 1]
        for cand in (chunk, re.sub(r",\s*([}\]])", r"\1", chunk)):
            try:
                json.loads(cand)
                return cand
            except json.JSONDecodeError:
                continue
    raise ValueError(f"not JSON: {text[:300]}")


def _guess_mime_type(data: bytes) -> str:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return "image/jpeg"


def find_agy(explicit: str = "") -> str | None:
    if explicit and Path(explicit).expanduser().exists():
        return str(Path(explicit).expanduser())
    for name in ("agy", "agy.exe"):
        found = shutil.which(name)
        if found:
            return found
    home = Path.home()
    cands = [home / ".local" / "bin" / "agy", home / ".gemini" / "antigravity-cli" / "bin" / "agy"]
    if sys.platform == "win32":
        local = Path(os.environ.get("LOCALAPPDATA", str(home / "AppData" / "Local")))
        cands = [local / "agy" / "bin" / "agy.exe", home / ".local" / "bin" / "agy.exe",
                 local / "Programs" / "agy" / "agy.exe", home / ".gemini" / "antigravity-cli" / "bin" / "agy.exe"] + cands
    return next((str(c) for c in cands if c.exists()), None)


def _schema_hint(schema: type[BaseModel]) -> str:
    return json.dumps(schema.model_json_schema(), ensure_ascii=False)


class AgyAsker:
    """`agy --print` in a fresh folder: task.md + the images, the answer in answer.json (stdout as a fallback)."""

    label = "agy"

    def __init__(self, model: str = "gemini-4-neon-low", binary: str = "", timeout_min: int = 8, tries: int = 2,
                 work_root: Path | None = None) -> None:
        self.model = model
        self.binary = binary
        self.timeout_min = timeout_min
        self.tries = tries
        self.work_root = work_root or Path(tempfile.gettempdir()) / "fl-api-agy"
        self.off_reason: str | None = None  # once agy says «not signed in» / out of quota, the run stops asking it

    def _cmd(self, exe: str, job: Path, short: str) -> list[str]:
        settings = job / ".agy-settings.json"
        settings.write_text(AGY_SAFE_SETTINGS, encoding="utf-8")
        cmd = [exe]
        if self.model:
            cmd += ["--model", self.model]
        return cmd + ["--add-dir", str(job), "--mode", "accept-edits", "--settings", str(settings),
                      "--print-timeout", f"{self.timeout_min}m", "--print", short]

    def ask(self, prompt: str, schema: type[M], images: list[Path] | None = None, temperature: float | None = None) -> M:
        if self.off_reason:
            raise LLMUnavailable(self.off_reason)
        exe = find_agy(self.binary)
        if not exe:
            self.off_reason = "agy not found"
            raise LLMUnavailable(self.off_reason)
        job = self.work_root / uuid.uuid4().hex[:12]
        job.mkdir(parents=True, exist_ok=True)
        try:
            names = []
            for i, src in enumerate(images or []):
                data = src.read_bytes()
                ext = {"image/png": ".png", "image/webp": ".webp"}.get(_guess_mime_type(data), ".jpg")
                (job / f"image_{i}{ext}").write_bytes(data)
                names.append(f"image_{i}{ext}")
            files = ("\n\nThe images are files in this folder — open and look at each one:\n"
                     + "\n".join(f"Image {i}: {n}" for i, n in enumerate(names))) if names else ""
            answer = job / "answer.json"
            (job / "task.md").write_text(
                f"{prompt}{files}\n\nAnswer with ONE JSON object that matches this JSON schema:\n{_schema_hint(schema)}\n\n"
                f"OUTPUT: write ONLY the JSON object to the file {answer} (UTF-8). Do not create or change any other "
                "files. Do not ask questions.",
                encoding="utf-8",
            )
            short = (f"Read the file {job / 'task.md'} and do the task in it. Working folder: {job}. "
                     f"Write the answer to {answer}. Do not create or change other files. Do not ask questions.")
            blob = ""
            for attempt in range(1, self.tries + 1):
                try:
                    proc = subprocess.run(self._cmd(exe, job, short), stdin=subprocess.DEVNULL, capture_output=True,
                                          text=True, encoding="utf-8", errors="replace", cwd=str(job),
                                          timeout=self.timeout_min * 60 + 60)
                    out, blob = proc.stdout or "", ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
                except subprocess.TimeoutExpired:
                    out, blob = "", "timed out"
                for raw in ((answer.read_text(encoding="utf-8-sig", errors="replace") if answer.exists() else ""), out):
                    if raw.strip():
                        try:
                            return schema.model_validate_json(extract_json(raw))
                        except Exception:  # noqa: BLE001 — not this one, try the next source / attempt
                            pass
                if AGY_TROUBLE_RE.search(blob):
                    self.off_reason = f"agy: {blob[-300:]}"
                    raise LLMUnavailable(self.off_reason)
                logger.warning("agy gave no JSON (attempt %d/%d): %s", attempt, self.tries, blob[-300:])
                time.sleep(3 * attempt)
            raise LLMUnavailable(f"agy gave no JSON after {self.tries} tries: {blob[-300:]}")
        finally:
            shutil.rmtree(job, ignore_errors=True)


class GeminiApiAsker:
    """The paid Gemini API (the pipeline's original way): structured output by the schema."""

    label = "api"

    def __init__(self, api_key: str, model: str) -> None:
        self.api_key = api_key
        self.model = model
        self._client = None

    def ask(self, prompt: str, schema: type[M], images: list[Path] | None = None, temperature: float | None = None) -> M:
        if not self.api_key:
            raise LLMUnavailable("GOOGLE_API_KEY is not set")
        from google import genai
        from google.genai import types

        if self._client is None:
            self._client = genai.Client(api_key=self.api_key)
        contents: list[object] = [prompt]
        for index, path in enumerate(images or []):
            data = path.read_bytes()
            contents.append(f"Image {index}:")
            contents.append(types.Part.from_bytes(data=data, mime_type=_guess_mime_type(data)))
        config = types.GenerateContentConfig(response_mime_type="application/json", response_schema=schema,
                                             **({"temperature": temperature} if temperature is not None else {}))
        response = call_with_retry(lambda: self._client.models.generate_content(model=self.model, contents=contents, config=config))
        return schema.model_validate_json(response.text)


class ChainAsker:
    """The first asker that answers; an unavailable one is skipped for the rest of the run."""

    def __init__(self, askers: list[JsonAsker]) -> None:
        self.askers = askers
        self.label = "+".join(a.label for a in askers)

    def ask(self, prompt: str, schema: type[M], images: list[Path] | None = None, temperature: float | None = None) -> M:
        errors: list[str] = []
        for asker in self.askers:
            try:
                return asker.ask(prompt, schema, images, temperature)
            except LLMUnavailable as exc:
                errors.append(f"{asker.label}: {exc}")
            except Exception as exc:  # noqa: BLE001 — a broken answer of one way is not the end: try the next
                logger.warning("%s failed: %s", asker.label, exc)
                errors.append(f"{asker.label}: {exc}")
        raise RuntimeError("no model answered — " + " | ".join(e[:300] for e in errors))
