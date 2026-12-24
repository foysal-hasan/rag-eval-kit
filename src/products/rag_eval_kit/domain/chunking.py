"""Ways to split documents. Chunks keep their positions, so each way is measured against the same evidence."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from itertools import pairwise
from math import ceil

from foundation.domain.errors import InvalidInput

WORD = re.compile(r"\S+")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n{2,}")
STRATEGY = re.compile(r"(fixed|sentence|section):(\d{1,4})(?::(\d{1,4}))?")
HEADING = re.compile(r"^#{1,6} ", re.M)
MAX_CHUNKS = 10_000
MAX_REPEATED = 3_000_000  # Words in all chunks together. An overlap counts the same words again.
type Span = tuple[int, int]


class Kind(StrEnum):
    FIXED = "fixed"
    SENTENCE = "sentence"
    SECTION = "section"


@dataclass(frozen=True)
class Chunk:
    id: str
    doc: str
    start: int
    end: int
    text: str
    reach: int  # Where the next chunk starts. Only white space is in between, which nobody misses.


@dataclass(frozen=True)
class Strategy:
    kind: Kind
    size: int  # words
    overlap: int = 0

    @property
    def name(self) -> str:
        return f"{self.kind}:{self.size}" + (f":{self.overlap}" if self.overlap else "")


def parse_strategy(text: str) -> Strategy:
    if match := STRATEGY.fullmatch(text.strip()):
        strategy = Strategy(Kind(match[1]), int(match[2]), int(match[3] or 0))
        overlap_fits = strategy.overlap < strategy.size and (strategy.kind is Kind.FIXED or not strategy.overlap)
        if 10 <= strategy.size <= 5000 and overlap_fits:
            return strategy
    raise InvalidInput(
        f"“{text[:60]}” is not a way to split. Use fixed:SIZE, fixed:SIZE:OVERLAP, sentence:SIZE or section:SIZE, "
        "with 10 to 5000 words and an overlap below the size."
    )


def check_size(texts: Iterable[str], strategy: Strategy) -> None:
    """Refuses work that would not fit in memory, before any of it is done."""
    if strategy.kind is not Kind.FIXED:
        return
    step = strategy.size - strategy.overlap
    chunks = sum(1 + max(0, ceil((len(text.split()) - strategy.size) / step)) for text in texts)
    if chunks > MAX_CHUNKS:
        raise too_many(strategy)
    if strategy.overlap and chunks * strategy.size > MAX_REPEATED:
        raise InvalidInput(f"{strategy.name} repeats too many words. Use a smaller overlap.")


def too_many(strategy: Strategy) -> InvalidInput:
    return InvalidInput(f"{strategy.name} makes more than {MAX_CHUNKS:,} chunks. Use larger chunks or fewer files.")


def split(doc: str, text: str, strategy: Strategy) -> list[Chunk]:
    if strategy.kind is Kind.FIXED:
        spans = _windows(text, (0, len(text)), strategy.size, strategy.overlap)
    elif strategy.kind is Kind.SENTENCE:
        spans = _pack(text, _sentences(text, (0, len(text))), strategy.size)
    else:  # One Markdown section per chunk. Long sections are packed by sentence.
        starts = sorted({0, *(m.start() for m in HEADING.finditer(text)), len(text)})
        spans = [s for section in pairwise(starts) for s in _pack(text, _sentences(text, section), strategy.size)]
    if len(spans) > MAX_CHUNKS:
        raise too_many(strategy)
    following = [*(start for start, _ in spans[1:]), 0]
    return [
        Chunk(f"{doc}#{i}", doc, a, b, text[a:b], max(b, after))
        for i, ((a, b), after) in enumerate(zip(spans, following, strict=False))
    ]


def _windows(text: str, within: Span, size: int, overlap: int = 0) -> list[Span]:
    words = [m.span() for m in WORD.finditer(text, *within)]
    spans = []
    for i in range(0, len(words), size - overlap):
        spans.append((words[i][0], words[min(i + size, len(words)) - 1][1]))
        if i + size >= len(words):
            break
    return spans


def _pack(text: str, units: Sequence[Span], size: int) -> list[Span]:
    """Joins neighbours until the next one would pass `size` words."""
    spans: list[Span] = []
    current: Span | None = None
    count = 0
    for start, end in units:
        words = len(text[start:end].split())
        if not words:
            continue
        if current and count + words > size:
            spans.append(current)
            current, count = None, 0
        if words > size:
            spans += _windows(text, (start, end), size)
            continue
        current, count = (current[0] if current else start, end), count + words
    return [*spans, current] if current else spans


def _sentences(text: str, within: Span) -> list[Span]:
    units, at = [], within[0]
    for end in SENTENCE_END.finditer(text, *within):
        units.append((at, end.start()))
        at = end.end()
    return [*units, (at, within[1])]
