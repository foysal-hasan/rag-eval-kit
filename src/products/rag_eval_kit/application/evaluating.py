"""Starting runs, calculating them in the background, and reading them again."""

from __future__ import annotations

import asyncio
from uuid import UUID

from foundation.domain.errors import InvalidInput, LimitReached, NotFound
from foundation.domain.files import text_lines
from foundation.domain.plans import PLANS
from products.rag_eval_kit.domain.chunking import parse_strategy
from products.rag_eval_kit.domain.comparison import compare, parse_questions
from products.rag_eval_kit.domain.metrics import percent
from products.rag_eval_kit.domain.runs import Item, Kind, NewRun, Outcome, Run, RunInfo, headline
from products.rag_eval_kit.domain.scoring import score

from .ports import RunUnits

EVALUATE_JOB = "rag_eval_kit.evaluate"
NOT_FOUND = "There is no such run."


class Evaluating:
    def __init__(self, units: RunUnits):
        self._units = units

    async def start(self, org_id: UUID, run: NewRun, actor: str) -> Run:
        for strategy in run.settings.strategies:
            parse_strategy(strategy)
        items = sum(1 for _ in text_lines(run.upload.rows))
        if not items:
            raise InvalidInput("The file has no rows.")
        async with self._units(org_id) as unit:
            await unit.store.lock()
            limit = PLANS[await unit.store.plan()].storage_items
            if await unit.store.item_count() + items > limit:
                raise LimitReached(
                    f"Your plan keeps {limit:,} questions and answers over all runs. Delete a run or upgrade."
                )
            run_id = await unit.store.add(run, items, actor)
            await unit.jobs.add(EVALUATE_JOB, {"run_id": str(run_id)}, org_id)
        return await self.get(org_id, run_id)

    async def evaluate(self, org_id: UUID, run_id: UUID) -> None:
        async with self._units(org_id) as unit:
            run = await unit.store.pending(run_id)
        if run is None:
            return
        try:
            outcome = await asyncio.to_thread(calculate, run)
        except InvalidInput as e:
            await self._fail(org_id, run_id, e.message)
            return
        async with self._units(org_id) as unit:
            await unit.store.save_outcome(run_id, outcome)

    async def give_up(self, org_id: UUID, run_id: UUID) -> None:
        await self._fail(
            org_id, run_id, "The app failed while calculating it. Delete this run and try again with fewer documents."
        )

    async def get(self, org_id: UUID, run_id: UUID) -> Run:
        async with self._units(org_id) as unit:
            run = await unit.store.get(run_id)
        if run is None:
            raise NotFound(NOT_FOUND)
        return run

    async def items(self, org_id: UUID, run_id: UUID, after: UUID | None, limit: int) -> list[Item]:
        await self.get(org_id, run_id)
        async with self._units(org_id) as unit:
            return await unit.store.items(run_id, after, limit)

    async def list(self, org_id: UUID, before: UUID | None, limit: int) -> list[RunInfo]:
        async with self._units(org_id) as unit:
            return await unit.store.list(before, limit)

    async def delete(self, org_id: UUID, run_id: UUID) -> None:
        async with self._units(org_id) as unit:
            if not await unit.store.delete(run_id):
                raise NotFound(NOT_FOUND)

    async def _fail(self, org_id: UUID, run_id: UUID, error: str) -> None:
        async with self._units(org_id) as unit:
            await unit.store.save_failure(run_id, error)


def calculate(run: NewRun) -> Outcome:
    settings, upload = run.settings, run.upload
    if run.kind is Kind.SCORES:
        summary, answers = score(upload.rows, settings.k)
        return Outcome(headline(summary), [(a.weakness, a) for a in answers], summary)
    strategies = [parse_strategy(s) for s in settings.strategies]
    questions = parse_questions(upload.rows, upload.docs)
    comparison, items = compare(upload.docs, questions, strategies, settings.k, settings.budget or 1)
    best = comparison.strategies[0]
    found = f"{best.name} finds {percent(best.summary['recall_budget'].mean)} of the evidence"
    scored = [(item.scores[best.name].recall_budget, item) for item in items]
    return Outcome(found, scored, best.summary, comparison)
