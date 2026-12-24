"""Request and response shapes."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from foundation.api.text import Text
from products.rag_eval_kit.domain.comparison import ComparedQuestion, Comparison
from products.rag_eval_kit.domain.faithfulness import CheckedJudgement
from products.rag_eval_kit.domain.metrics import Stat
from products.rag_eval_kit.domain.runs import (
    JudgeStatus,
    Kind,
    Measure,
    NewRun,
    Run,
    RunSettings,
    Status,
    Upload,
    below_minimum,
)
from products.rag_eval_kit.domain.scoring import ScoredAnswer

MAX_INPUT = 5_000_000


Name = Annotated[Text, Field(max_length=200)]
DocumentName = Annotated[Text, Field(min_length=1, max_length=300)]
Jsonl = Annotated[Text, Field(max_length=MAX_INPUT)]


class ComparisonIn(BaseModel):
    name: Name = ""
    docs: dict[DocumentName, Annotated[Text, Field(max_length=MAX_INPUT)]] = Field(
        min_length=1, max_length=500, description="File name to text"
    )
    questions_jsonl: Jsonl = Field(
        description="One object on each line: id, question, and evidence, a list of objects with doc and quote"
    )
    strategies: list[Annotated[Text, Field(max_length=60)]] = Field(
        min_length=1, max_length=12, examples=[["fixed:150:30", "sentence:60", "section:150"]]
    )
    k: int = Field(default=3, ge=1, le=100)
    budget: int = Field(default=200, ge=1, le=100_000, description="Words of context that each strategy may use")

    def run(self) -> NewRun:
        settings = RunSettings(k=self.k, budget=self.budget, strategies=self.strategies)
        upload = Upload(rows=self.questions_jsonl, docs=self.docs)
        return NewRun(Kind.COMPARISON, self.name.strip() or "Comparison", settings, upload)


class ScoresIn(BaseModel):
    name: Name = ""
    rows_jsonl: Jsonl = Field(
        description="One object on each line: id, question, then retrieved with relevant ids (or a map of id to "
        "grade), and/or answer with contexts"
    )
    k: int = Field(default=5, ge=1, le=1000)
    minimums: dict[Measure, Annotated[float, Field(ge=0, le=1)]] = Field(
        default={}, description="For automatic checks: see `below_minimum` in the result"
    )

    def run(self) -> NewRun:
        settings = RunSettings(k=self.k, minimums=self.minimums)
        return NewRun(Kind.SCORES, self.name.strip() or "Recorded output", settings, Upload(rows=self.rows_jsonl))


class RunInfoOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    kind: Kind
    name: str
    status: Status
    items: int
    headline: str | None
    created_by: str
    created_at: datetime


class RunOut(RunInfoOut):
    settings: RunSettings
    error: str | None = Field(description="Why the run could not be calculated")
    summary: dict[str, Stat] = Field(description="For a comparison, the values of the best strategy")
    comparison: Comparison | None
    judge_status: JudgeStatus
    judge_error: str | None = Field(description="Why the last round of judging stopped")
    judge_by: str | None
    answers: int = Field(description="Answers with contexts, which the AI can judge")
    judged: int
    below_minimum: list[Measure] = Field(description="Measures below their minimum, or without a value")

    @classmethod
    def of(cls, run: Run) -> RunOut:
        ready = run.status is Status.READY
        return cls(**vars(run), below_minimum=below_minimum(run.settings.minimums, run.summary) if ready else [])


class ItemOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    question: ComparedQuestion | None = Field(description="Only in a comparison")
    answer: ScoredAnswer | None = Field(description="Only in scores")
    judgement: CheckedJudgement | None
    judge_error: str | None
