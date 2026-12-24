"""Storage the evaluations need. Each unit of work belongs to one organization."""

from __future__ import annotations

import builtins
from collections.abc import Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from typing import Protocol
from uuid import UUID

from foundation.application.ports import JobQueue
from products.rag_eval_kit.domain.faithfulness import CheckedJudgement
from products.rag_eval_kit.domain.metrics import Stat
from products.rag_eval_kit.domain.runs import Item, NewRun, Outcome, Run, RunInfo
from products.rag_eval_kit.domain.scoring import ScoredAnswer


@dataclass(frozen=True)
class Verdict:
    """The judgement of one answer, or why there is none."""

    item_id: UUID
    judgement: CheckedJudgement | None = None
    error: str | None = None


class RunStore(Protocol):
    async def plan(self) -> str: ...
    async def lock(self) -> None:
        """Serialize changes that are checked against the plan's limit."""

    async def item_count(self) -> int: ...
    async def add(self, run: NewRun, items: int, actor: str) -> UUID: ...
    async def get(self, run_id: UUID) -> Run | None: ...
    async def list(self, before: UUID | None, limit: int) -> builtins.list[RunInfo]: ...
    async def items(self, run_id: UUID, after: UUID | None, limit: int) -> builtins.list[Item]:
        """The weakest first."""

    async def delete(self, run_id: UUID) -> bool: ...

    async def pending(self, run_id: UUID) -> NewRun | None:
        """The input of a run that still has to be calculated."""

    async def save_outcome(self, run_id: UUID, outcome: Outcome) -> bool:
        """Only while the run is being calculated. The uploaded text is deleted."""

    async def save_failure(self, run_id: UUID, error: str) -> bool:
        """Only while the run is being calculated. The uploaded text is deleted."""

    # Judging
    async def start_judging(self, run_id: UUID, actor: str) -> int | None:
        """Return the new round's number, or None if the answers are being judged already."""

    async def is_judging(self, run_id: UUID, judge_run: int) -> bool:
        """Locks the run, so that a newer round cannot start in this transaction."""

    async def unjudged(self, run_id: UUID, judge_run: int, limit: int) -> builtins.list[tuple[UUID, ScoredAnswer]]:
        """Answers without a judgement that this round has not tried."""

    async def save_verdicts(self, judge_run: int, verdicts: Sequence[Verdict]) -> None: ...
    async def faithfulness(self, run_id: UUID) -> builtins.list[float]: ...
    async def last_judge_error(self, run_id: UUID) -> str | None: ...
    async def finish_judging(
        self, run_id: UUID, judge_run: int, error: str | None, summary: Mapping[str, Stat], headline: str
    ) -> bool:
        """Only if this round is still the current one."""


class RunUnit(Protocol):
    @property
    def store(self) -> RunStore: ...
    @property
    def jobs(self) -> JobQueue: ...


class RunUnits(Protocol):
    def __call__(self, org_id: UUID) -> AbstractAsyncContextManager[RunUnit]: ...
