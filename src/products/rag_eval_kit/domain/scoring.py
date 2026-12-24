"""Scores the recorded output of an existing retrieval-augmented system."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, Field

from foundation.domain.errors import InvalidInput

from .faithfulness import CheckedSentence, screen
from .inputs import MAX_ID, MAX_TEXT, is_text, read_rows
from .metrics import Stat, ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank, share

MAX_ROWS = 1000
MAX_IDS = 1000
MAX_GRADE = 1000
MAX_CONTEXTS = 100
MAX_CONTEXT = 100_000  # characters for one answer
MEASURES = ("recall", "precision", "mrr", "ndcg", "word_overlap")


class ScoredAnswer(BaseModel):
    id: str
    question: str
    recall: float | None = None
    precision: float | None = None
    mrr: float | None = None
    ndcg: float | None = None
    missed: list[str] = Field(default=[], description="Relevant ids that are not in the first k")
    answer: str | None = None
    contexts: list[str] | None = None
    word_overlap: float | None = None
    sentences: list[CheckedSentence] = []

    @property
    def weakness(self) -> float:
        return min(v for v in (self.recall, self.word_overlap, 1.0) if v is not None)


def score(text: str, k: int) -> tuple[dict[str, Stat], list[ScoredAnswer]]:
    """The mean of each measure, and the answers with the weakest first."""
    items = [_score_row(key, row, k) for key, row in read_rows(text, "Recorded output", MAX_ROWS).items()]
    values = {m: [v for i in items if (v := getattr(i, m)) is not None] for m in MEASURES}
    return {m: share(v) for m, v in values.items() if v}, sorted(items, key=lambda i: i.weakness)


def _score_row(key: str, row: Mapping[str, Any], k: int) -> ScoredAnswer:
    question = row.get("question")
    if question is not None and not is_text(question):
        raise InvalidInput(f"{key}: the question must be text of up to {MAX_TEXT:,} characters.")
    item = ScoredAnswer(id=key, question=question or "")
    ranked, gains = row.get("retrieved"), _gains(key, row.get("relevant"))
    if ranked is not None and gains:
        if not isinstance(ranked, list) or len(ranked) > MAX_IDS or not all(map(_is_id, ranked)):
            raise InvalidInput(f"{key}: retrieved must be a list of up to {MAX_IDS} ids.")
        ids = list(dict.fromkeys(map(str, ranked)))
        item.recall, item.precision = recall_at_k(ids, gains, k), precision_at_k(ids, gains, k)
        item.mrr, item.ndcg = reciprocal_rank(ids, gains), ndcg_at_k(ids, gains, k)
        item.missed = sorted(gains.keys() - set(ids[:k]))
    answer, contexts = row.get("answer"), row.get("contexts")
    if answer is not None and contexts is not None:
        if not is_text(answer) or not isinstance(contexts, list) or not all(isinstance(c, str) for c in contexts):
            raise InvalidInput(f"{key}: answer must be text and contexts a list of texts.")
        if len(contexts) > MAX_CONTEXTS or sum(map(len, contexts)) > MAX_CONTEXT:
            raise InvalidInput(f"{key}: up to {MAX_CONTEXTS} contexts with {MAX_CONTEXT:,} characters are allowed.")
        item.answer, item.contexts = answer, contexts
        item.word_overlap, item.sentences = screen(answer, contexts)
    if item.recall is None and item.answer is None:
        raise InvalidInput(f"{key}: needs retrieved with relevant, or answer with contexts.")
    return item


def _gains(key: str, relevant: object) -> dict[str, float]:
    """Grades above 0 by id. A plain list of ids gives each the grade 1."""
    if relevant is None:
        return {}
    if isinstance(relevant, list) and len(relevant) <= MAX_IDS and all(map(_is_id, relevant)):
        return {str(d): 1.0 for d in relevant}
    if isinstance(relevant, dict) and len(relevant) <= MAX_IDS and all(map(_is_grade, relevant.values())):
        if all(map(_is_id, relevant)):
            return {d: float(g) for d, g in relevant.items() if g > 0}
    raise InvalidInput(f"{key}: relevant must be a list of up to {MAX_IDS} ids, or a map of id to grade.")


def _is_id(value: object) -> bool:
    return isinstance(value, str | int) and not isinstance(value, bool) and len(str(value)) <= MAX_ID


def _is_grade(value: object) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value <= MAX_GRADE
    )
