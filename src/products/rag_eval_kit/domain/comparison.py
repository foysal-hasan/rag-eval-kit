"""Compares ways to split documents. Each gets the same number of words of context, so large chunks have no
advantage, and is measured by how much of the known evidence is inside."""

from __future__ import annotations

import time
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import accumulate

from pydantic import BaseModel, Field

from foundation.domain.errors import InvalidInput

from .chunking import MAX_CHUNKS, WORD, Chunk, Strategy, check_size, split, too_many
from .inputs import is_text, read_rows
from .metrics import Stat, ndcg_at_k, reciprocal_rank, share, stat
from .retrieval import BM25

MAX_QUESTIONS = 500
MAX_EVIDENCE = 20
MAX_SECONDS = 240
MAX_PROBLEMS = 20
MIN_DIFFERENT = 6  # With fewer, chance alone can put one way ahead each time (2 in 2^6 is 3%).
SHOWN_CHUNKS = 5
SHOWN_TEXT = 300


@dataclass(frozen=True)
class Place:
    """Part of a document."""

    doc: str
    start: int
    end: int


@dataclass(frozen=True)
class Question:
    id: str
    text: str
    evidence: Sequence[Place]


class Scores(BaseModel):
    recall_budget: float = Field(description="Share of the evidence inside the fixed number of words")
    recall_k: float = Field(description="Share of the evidence in the first k chunks")
    mrr: float
    ndcg: float
    words_k: int = Field(description="Words in the first k chunks")


class Retrieved(BaseModel):
    id: str
    text: str


class ComparedQuestion(BaseModel):
    id: str
    question: str
    scores: dict[str, Scores] = Field(description="For each strategy")
    top: list[Retrieved] = Field(description="What the best strategy found first")


class StrategyResult(BaseModel):
    name: str
    chunks: int
    summary: dict[str, Stat]
    gap_to_best: Stat | None = Field(default=None, description="How far behind the best, question by question")


class Comparison(BaseModel):
    clear_winner: bool = Field(description="True only if every gap to the best is above zero, on enough questions")
    strategies: list[StrategyResult] = Field(description="Best first")


def parse_questions(text: str, docs: Mapping[str, str]) -> list[Question]:
    sources = {name: Source(name, content) for name, content in docs.items()}
    questions, problems = [], []
    for key, row in read_rows(text, "Questions", MAX_QUESTIONS).items():
        items = row.get("evidence")
        if not is_text(row.get("question")) or not isinstance(items, list) or not 0 < len(items) <= MAX_EVIDENCE:
            problems.append(f"{key}: needs a question and 1 to {MAX_EVIDENCE} pieces of evidence")
            continue
        places = []
        for item in items:
            doc, quote = (item.get("doc"), item.get("quote")) if isinstance(item, dict) else (None, None)
            source = sources.get(doc) if isinstance(doc, str) else None
            place = source.find(quote) if source and isinstance(quote, str) and is_text(quote) else None
            if place:
                places.append(place)
            else:
                problems.append(f"{key}: “{str(quote)[:60]}” is not in the document “{str(doc)[:60]}”")
        questions.append(Question(key, row["question"], places))
    if problems:
        more = len(problems) - MAX_PROBLEMS
        rest = [f"and {more} more"] if more > 0 else []
        raise InvalidInput("Some evidence was not found. " + "; ".join(problems[:MAX_PROBLEMS] + rest) + ".")
    return questions


class Source:
    """A document to find quotes in. Differences in white space do not matter.

    Plain text search on single-spaced words: a pattern for this takes hours on hostile input."""

    def __init__(self, doc: str, text: str):
        spans = [m.span() for m in WORD.finditer(text)]
        self._doc, self._starts = doc, [start for start, _ in spans]
        self._text = " ".join(text[start:end] for start, end in spans)
        self._offsets = list(accumulate((end - start + 1 for start, end in spans), initial=0))[:-1]

    def find(self, quote: str) -> Place | None:
        wanted = " ".join(WORD.findall(quote))
        at = self._text.find(wanted) if wanted else -1
        return Place(self._doc, self._original(at), self._original(at + len(wanted) - 1) + 1) if at >= 0 else None

    def _original(self, position: int) -> int:
        word = bisect_right(self._offsets, position) - 1
        return self._starts[word] + position - self._offsets[word]


def compare(
    docs: Mapping[str, str], questions: Sequence[Question], strategies: Iterable[Strategy], k: int, budget: int
) -> tuple[Comparison, list[ComparedQuestion]]:
    """The result, and the questions with the weakest first."""
    deadline = time.monotonic() + MAX_SECONDS
    tried = [_try(docs, questions, s, k, budget, deadline) for s in dict.fromkeys(strategies)]
    tried.sort(key=lambda t: (-t.result.summary["recall_budget"].mean, -t.result.summary["mrr"].mean, t.result.name))
    best, *others = tried
    clear = bool(others)
    for other in others:
        gaps = [a.recall_budget - b.recall_budget for a, b in zip(best.scores, other.scores, strict=True)]
        gap = other.result.gap_to_best = stat(gaps)
        clear = clear and gap.low > 0 and sum(g != 0 for g in gaps) >= MIN_DIFFERENT
    results = [t.result for t in tried]
    items = [
        ComparedQuestion(id=q.id, question=q.text, scores={t.result.name: t.scores[i] for t in tried}, top=best.top[i])
        for i, q in enumerate(questions)
    ]
    items.sort(key=lambda item: item.scores[best.result.name].recall_budget)
    return Comparison(clear_winner=clear, strategies=results), items


@dataclass(frozen=True)
class _Trial:
    result: StrategyResult
    scores: list[Scores]
    top: list[list[Retrieved]]


def _try(
    docs: Mapping[str, str], questions: Sequence[Question], strategy: Strategy, k: int, budget: int, deadline: float
) -> _Trial:
    check_size(docs.values(), strategy)
    by_doc = {name: split(name, text, strategy) for name, text in docs.items()}
    chunks = [c for part in by_doc.values() for c in part]
    if not chunks:
        raise InvalidInput("The documents contain no text.")
    if len(chunks) > MAX_CHUNKS:
        raise too_many(strategy)
    index = BM25([c.text for c in chunks])
    scores, top = [], []
    for question in questions:
        if time.monotonic() > deadline:
            raise InvalidInput(f"This took longer than {MAX_SECONDS // 60} minutes. Use fewer documents or questions.")
        ranked = [chunks[i] for i in index.search(question.text)]
        scores.append(_score(question.evidence, ranked, by_doc, k, budget))
        top.append([Retrieved(id=c.id, text=c.text[:SHOWN_TEXT]) for c in ranked[: min(k, SHOWN_CHUNKS)]])
    summary = {
        name: (stat if name == "words_k" else share)([getattr(s, name) for s in scores]) for name in Scores.model_fields
    }
    return _Trial(StrategyResult(name=strategy.name, chunks=len(chunks), summary=summary), scores, top)


def _score(
    evidence: Sequence[Place], ranked: Sequence[Chunk], by_doc: Mapping[str, Sequence[Chunk]], k: int, budget: int
) -> Scores:
    ids, gains = [c.id for c in ranked], dict.fromkeys(relevant(evidence, by_doc), 1.0)
    first = ranked[:k]
    return Scores(
        recall_budget=coverage(evidence, within_budget(ranked, budget)),
        recall_k=coverage(evidence, [Place(c.doc, c.start, c.reach) for c in first]),
        mrr=reciprocal_rank(ids, gains),
        ndcg=ndcg_at_k(ids, gains, k),
        words_k=sum(len(c.text.split()) for c in first),
    )


def coverage(evidence: Sequence[Place], found: Sequence[Place]) -> float:
    """Share of the evidence, in characters, that is inside `found`. What overlaps counts once."""
    wanted, got = _merge(evidence), _merge(found)
    inside = sum(
        max(0, min(b, d) - max(a, c)) for doc, spans in wanted.items() for a, b in spans for c, d in got.get(doc, ())
    )
    return inside / sum(b - a for spans in wanted.values() for a, b in spans)


def _merge(places: Sequence[Place]) -> dict[str, list[tuple[int, int]]]:
    merged: defaultdict[str, list[tuple[int, int]]] = defaultdict(list)
    for p in sorted(places, key=lambda p: (p.doc, p.start)):
        spans = merged[p.doc]
        if spans and p.start <= spans[-1][1]:
            spans[-1] = (spans[-1][0], max(spans[-1][1], p.end))
        else:
            spans.append((p.start, p.end))
    return merged


def within_budget(ranked: Sequence[Chunk], budget: int) -> list[Place]:
    """Fills a fixed number of words. The last chunk is cut to fit."""
    places = []
    for chunk in ranked:
        ends = [m.end() for m in WORD.finditer(chunk.text)]
        if budget <= 0:
            break
        whole = len(ends) <= budget
        places.append(Place(chunk.doc, chunk.start, chunk.reach if whole else chunk.start + ends[budget - 1]))
        budget -= len(ends)
    return places


def relevant(evidence: Sequence[Place], by_doc: Mapping[str, Sequence[Chunk]]) -> set[str]:
    """A chunk is relevant if it holds at least half of a quote, or the largest share of it."""
    found = set()
    for place in evidence:
        chunks = by_doc[place.doc]  # Both starts and ends go up, so the chunks that touch the quote are neighbours.
        first = bisect_right(chunks, place.start, key=lambda c: c.end)
        last = bisect_left(chunks, place.end, key=lambda c: c.start)
        shares = {c.id: min(place.end, c.end) - max(place.start, c.start) for c in chunks[first:last]}
        best = max(shares.values(), default=0)
        found |= {key for key, n in shares.items() if n == best or n * 2 >= place.end - place.start}
    return found
