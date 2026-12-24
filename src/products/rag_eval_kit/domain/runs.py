"""Saved runs: a comparison of ways to split documents, or the scores of recorded output."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from uuid import UUID

from pydantic import BaseModel, Field

from .comparison import ComparedQuestion, Comparison
from .faithfulness import CheckedJudgement
from .metrics import Stat, percent
from .scoring import ScoredAnswer

FAITHFULNESS = "faithfulness"


class Kind(StrEnum):
    COMPARISON = "comparison"
    SCORES = "scores"


class Status(StrEnum):
    WORKING = "working"
    READY = "ready"
    FAILED = "failed"


class JudgeStatus(StrEnum):
    NONE = "none"
    WORKING = "working"
    READY = "ready"
    FAILED = "failed"


class Measure(StrEnum):
    RECALL = "recall"
    PRECISION = "precision"
    MRR = "mrr"
    NDCG = "ndcg"
    WORD_OVERLAP = "word_overlap"
    FAITHFULNESS = FAITHFULNESS


class RunSettings(BaseModel):
    k: int
    budget: int | None = Field(default=None, description="Words of context for each strategy")
    strategies: list[str] = []
    minimums: dict[Measure, float] = Field(default={}, description="The run fails its check below these means")


class Upload(BaseModel):
    """Deleted after it was read."""

    rows: str
    docs: dict[str, str] = {}


@dataclass(frozen=True)
class NewRun:
    kind: Kind
    name: str
    settings: RunSettings
    upload: Upload


@dataclass(frozen=True)
class RunInfo:
    id: UUID
    kind: Kind
    name: str
    status: Status
    items: int
    headline: str | None
    created_by: str
    created_at: datetime


@dataclass(frozen=True)
class Run(RunInfo):
    settings: RunSettings
    error: str | None
    summary: Mapping[str, Stat]
    comparison: Comparison | None
    judge_status: JudgeStatus
    judge_run: int
    judge_error: str | None
    judge_by: str | None
    answers: int  # with their contexts, so they can be judged
    judged: int


@dataclass(frozen=True)
class Item:
    id: UUID
    question: ComparedQuestion | None
    answer: ScoredAnswer | None
    judgement: CheckedJudgement | None
    judge_error: str | None


@dataclass(frozen=True)
class Outcome:
    """What a finished run saves."""

    headline: str
    items: Sequence[tuple[float, ComparedQuestion | ScoredAnswer]]  # each after its score, the weakest first
    summary: Mapping[str, Stat]
    comparison: Comparison | None = None


def below_minimum(minimums: Mapping[Measure, float], summary: Mapping[str, Stat]) -> list[Measure]:
    """A measure without a value has not passed."""
    return [m for m, least in minimums.items() if m not in summary or summary[m].mean < least]


def headline(summary: Mapping[str, Stat]) -> str:
    shown = {Measure.RECALL: "recall", Measure.NDCG: "nDCG", Measure.WORD_OVERLAP: "word overlap",
             Measure.FAITHFULNESS: "faithfulness"}
    return ", ".join(f"{name} {percent(summary[m].mean)}" for m, name in shown.items() if m in summary)
