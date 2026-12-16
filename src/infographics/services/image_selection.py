from __future__ import annotations

from pathlib import Path
from typing import Protocol

from pydantic import BaseModel

from src.infographics.categories import CATEGORIES
from src.infographics.models import ImageCandidate
from src.infographics.services.llm import JsonAsker

_INSTRUCTION = """You are choosing the single best image to represent {name} —
{subject_noun} from history — for a historical documentary/infographic video.

Below are {count} candidate images, numbered 0 to {last}. Pick the ONE that
best shows {name}:
{image_rules}
- Among candidates that clear all of the above, prefer the more visually
  appealing and informative one: sharp, well-preserved, well-composed over
  blurry, damaged, heavily cropped, or low quality. All else equal, a
  cleaner presentation (tighter crop, less surrounding clutter) wins.
- If NONE of the candidates clear the bar, say so instead of picking the
  least-bad option.
{context}"""

_CONTEXT = """
The script paragraph this image will illustrate is quoted below. Use it to
pin down WHICH {name} is meant — the era, role and setting — and reject
any candidate that shows a different subject of the same name (e.g. a modern
namesake when the paragraph is about a medieval one):
\"\"\"{paragraph}\"\"\"
"""



class _Selection(BaseModel):
    best_index: int | None = None


class ImageSelectionService(Protocol):
    def pick_best(
        self,
        name: str,
        candidates: list[tuple[ImageCandidate, Path]],
        context: str | None = None,
        category: str = "people",
    ) -> ImageCandidate | None: ...


class GeminiImageSelectionService:
    """Compares a small batch of already-downloaded candidates in one call
    and picks the single best one — not just "does this show the person"
    but "which of these shows them most clearly and attractively" — instead
    of settling for whichever candidate happened to be tried first.
    """

    def __init__(self, asker: JsonAsker) -> None:
        self._ask = asker

    def pick_best(
        self,
        name: str,
        candidates: list[tuple[ImageCandidate, Path]],
        context: str | None = None,
        category: str = "people",
    ) -> ImageCandidate | None:
        if not candidates:
            return None

        spec = CATEGORIES.get(category, CATEGORIES["people"])
        context_block = _CONTEXT.format(name=name, paragraph=context) if context else ""
        prompt = _INSTRUCTION.format(
            name=name,
            subject_noun=spec.subject_noun,
            image_rules=spec.image_rules,
            count=len(candidates),
            last=len(candidates) - 1,
            context=context_block,
        )
        # Picking the best portrait is a judgment call, not creative generation — deterministic where the way allows.
        parsed = self._ask.ask(prompt, _Selection, images=[path for _, path in candidates], temperature=0.0)
        if parsed.best_index is None or not (0 <= parsed.best_index < len(candidates)):
            return None
        return candidates[parsed.best_index][0]
