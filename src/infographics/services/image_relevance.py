from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel, Field

from src.infographics.categories import CATEGORIES
from src.infographics.models import ImageCandidate
from src.infographics.services.llm import JsonAsker
from src.infographics.services.wikimedia import WikimediaSearchService

_INSTRUCTION = """A search for "{query}" — {subject_noun} from history — on
Wikimedia Commons returned the file titles below. Some titles only match
because they share a word with the query by coincidence: the same word can
also name a species, a lunar crater, an unrelated place, or something else
entirely (e.g. a query for "Polybius" can pull in the moth species "Phocides
polybius"; a query for "Galen" can pull in the lunar crater "Galen").

For each numbered title, decide whether the file plausibly pictures the
subject itself, judged by these rules:
{image_rules}

Reject anything merely associated with the subject without picturing it,
and anything that happens to share the word. Return the numbers of the
titles that plausibly show the subject.

Titles:
{titles}
"""


class _RelevantIndices(BaseModel):
    relevant_indices: list[int] = Field(default_factory=list)


class ImageRelevanceService(Protocol):
    def filter_relevant(
        self, query: str, candidates: list[ImageCandidate], category: str = "people"
    ) -> list[ImageCandidate]: ...


class GeminiImageRelevanceService:
    """Which Commons titles picture the subject — one text-only question (agy first, the API as a fallback)."""

    def __init__(self, asker: JsonAsker) -> None:
        self._ask = asker

    def filter_relevant(
        self, query: str, candidates: list[ImageCandidate], category: str = "people"
    ) -> list[ImageCandidate]:
        if not candidates:
            return []

        spec = CATEGORIES.get(category, CATEGORIES["people"])
        titles = "\n".join(f"{i}: {c.title}" for i, c in enumerate(candidates))
        parsed = self._ask.ask(
            _INSTRUCTION.format(query=query, subject_noun=spec.subject_noun, image_rules=spec.image_rules, titles=titles),
            _RelevantIndices,
        )
        return [candidates[i] for i in parsed.relevant_indices if 0 <= i < len(candidates)]


class VerifiedWikimediaSearchService:
    """Wraps a WikimediaSearchService with an LLM relevance check. Keyword
    matching alone (see CommonsSearchService) lets same-word-different-subject
    results through for names that double as scientific/astronomical terms —
    this catches what the cheap filter can't.
    """

    def __init__(self, search: WikimediaSearchService, relevance: ImageRelevanceService) -> None:
        self._search = search
        self._relevance = relevance

    def search(self, query: str, category: str = "people") -> list[ImageCandidate]:
        candidates = self._search.search(query, category)
        return self._relevance.filter_relevant(query, candidates, category)
