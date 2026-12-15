"""The card pipeline asks agy by subscription first, the paid API as a fallback (15.12: the API key's prepayment ran out)."""

import json
import stat
import sys
from pathlib import Path

import pytest
from pydantic import BaseModel

from src.infographics.config import CliSettings, GoogleAISettings, Settings, build_asker
from src.infographics.models import ImageCandidate
from src.infographics.services.image_relevance import GeminiImageRelevanceService
from src.infographics.services.image_selection import GeminiImageSelectionService
from src.infographics.services.llm import AgyAsker, ChainAsker, GeminiApiAsker, LLMUnavailable

FAKE_AGY = """#!{python}
import json, re, sys
from pathlib import Path
args = sys.argv[1:]
assert "--mode" in args and args[args.index("--mode") + 1] == "accept-edits"
assert "--dangerously-skip-permissions" not in args
job = Path(args[args.index("--add-dir") + 1])
task = (job / "task.md").read_text(encoding="utf-8")
log = Path({log!r})
log.write_text(log.read_text() + json.dumps({{"model": args[args.index("--model") + 1], "files": sorted(p.name for p in job.iterdir())}}) + "\\n") if log.exists() else log.write_text("")
mode = {mode!r}
if mode == "signed-out":
    print("Error: Please sign in to view available models.")
    sys.exit(1)
if "best_index" in task:
    answer = {{"best_index": 1}}
elif "relevant_indices" in task:
    answer = {{"relevant_indices": [0, 2]}}
else:
    answer = {{}}
if mode == "stdout":
    print("```json\\n" + json.dumps(answer) + "\\n```")
else:
    (job / "answer.json").write_text(json.dumps(answer), encoding="utf-8")
"""


def _fake_agy(tmp_path: Path, mode: str = "file") -> tuple[Path, Path]:
    exe = tmp_path / "agy"
    log = tmp_path / "agy.log"
    log.write_text("")
    exe.write_text(FAKE_AGY.format(python=sys.executable, log=str(log), mode=mode))
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    return exe, log


def _cand(n: int) -> ImageCandidate:
    return ImageCandidate(title=f"File:{n}.jpg", url=f"https://x/{n}.jpg", source_id=str(n))


@pytest.mark.skipif(sys.platform == "win32", reason="the fake agy is a POSIX script")
@pytest.mark.parametrize("mode", ["file", "stdout"])
def test_relevance_and_selection_through_agy(tmp_path: Path, mode: str):
    exe, log = _fake_agy(tmp_path, mode)
    asker = AgyAsker("gemini-4-neon-low", str(exe), work_root=tmp_path / "jobs")
    relevant = GeminiImageRelevanceService(asker).filter_relevant("William the Conqueror", [_cand(0), _cand(1), _cand(2)])
    assert [c.source_id for c in relevant] == ["0", "2"]

    images = []
    for n in range(3):
        path = tmp_path / f"c{n}.jpg"
        path.write_bytes(b"\xff\xd8jpg" + bytes([n]))
        images.append((_cand(n), path))
    best = GeminiImageSelectionService(asker).pick_best("William", images, context="In 1066 William landed.")
    assert best is not None and best.source_id == "1"

    calls = [json.loads(line) for line in log.read_text().splitlines() if line]
    assert calls[-1]["model"] == "gemini-4-neon-low"
    assert {"image_0.jpg", "image_1.jpg", "image_2.jpg", "task.md"} <= set(calls[-1]["files"])
    assert not list((tmp_path / "jobs").iterdir())  # each call's folder is removed


@pytest.mark.skipif(sys.platform == "win32", reason="the fake agy is a POSIX script")
def test_agy_signed_out_falls_back_to_the_api_and_stays_off(tmp_path: Path):
    exe, log = _fake_agy(tmp_path, "signed-out")

    class Api:
        label = "api"
        calls = 0

        def ask(self, prompt, schema, images=None, temperature=None):
            Api.calls += 1
            return schema(relevant_indices=[1])

    agy = AgyAsker("gemini-4-neon-low", str(exe), work_root=tmp_path / "jobs")
    service = GeminiImageRelevanceService(ChainAsker([agy, Api()]))
    for _ in range(3):
        assert [c.source_id for c in service.filter_relevant("Harold", [_cand(0), _cand(1)])] == ["1"]
    assert Api.calls == 3
    assert len([line for line in log.read_text().splitlines() if line]) == 1  # agy asked once, then skipped
    assert "sign in" in agy.off_reason


def test_no_agy_and_no_key_is_a_clear_error(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr("src.infographics.services.llm.find_agy", lambda explicit="": None)
    asker = build_asker(Settings(google=GoogleAISettings(api_key=""), cli=CliSettings(work_dir=tmp_path)))

    class Answer(BaseModel):
        x: int = 0

    with pytest.raises(RuntimeError, match="agy not found"):
        asker.ask("q", Answer)


def test_build_asker_modes(tmp_path: Path):
    both = build_asker(Settings(google=GoogleAISettings(api_key="k"), cli=CliSettings(work_dir=tmp_path)))
    assert isinstance(both, ChainAsker) and [a.label for a in both.askers] == ["agy", "api"]
    only_api = build_asker(Settings(google=GoogleAISettings(api_key="k"), cli=CliSettings(mode="api")))
    assert isinstance(only_api, GeminiApiAsker)
    with pytest.raises(LLMUnavailable):
        GeminiApiAsker("", "m").ask("q", BaseModel)
