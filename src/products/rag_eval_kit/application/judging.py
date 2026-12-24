"""Asks the AI whether each answer is supported by its context.

Each job judges a few answers and hands over to the next, so that a long run does not hold a worker."""

from __future__ import annotations

import asyncio
from uuid import UUID

from foundation.application.ports import LanguageModel
from foundation.domain.errors import Conflict, LimitReached, NotFound, Unavailable
from products.rag_eval_kit.domain.faithfulness import INSTRUCTIONS, Judgement, build_prompt, verify
from products.rag_eval_kit.domain.metrics import share
from products.rag_eval_kit.domain.runs import FAITHFULNESS, JudgeStatus, Run, headline
from products.rag_eval_kit.domain.scoring import ScoredAnswer

from .evaluating import NOT_FOUND
from .ports import RunUnits, Verdict

PRODUCT = "rag-eval-kit"
JUDGE_JOB = "rag_eval_kit.judge"
ANSWERS_PER_JOB = 5


class Judging:
    def __init__(self, units: RunUnits, model: LanguageModel):
        self._units, self._model = units, model

    async def start(self, org_id: UUID, run_id: UUID, actor: str) -> Run:
        """Judges the answers that have no judgement yet."""
        async with self._units(org_id) as unit:
            run = await unit.store.get(run_id)
            if run is None:
                raise NotFound(NOT_FOUND)
            if run.judge_status is not JudgeStatus.WORKING and run.judged == run.answers:
                raise Conflict("This run has no answers left to judge." if run.answers else
                               "This run has no answers with contexts to judge.")
            judge_run = await unit.store.start_judging(run_id, actor)
            if judge_run is None:
                raise Conflict("The answers are being judged already.")
            await unit.jobs.add(JUDGE_JOB, {"run_id": str(run_id), "judge_run": judge_run}, org_id)
            started = await unit.store.get(run_id)
        if started is None:
            raise NotFound(NOT_FOUND)
        return started

    async def judge(self, org_id: UUID, run_id: UUID, judge_run: int) -> None:
        async with self._units(org_id) as unit:
            if not await unit.store.is_judging(run_id, judge_run):
                return
            waiting, plan = await unit.store.unjudged(run_id, judge_run, ANSWERS_PER_JOB), await unit.store.plan()
        if not waiting:
            await self._finish(org_id, run_id, judge_run)
            return
        async with asyncio.TaskGroup() as group:
            asked = [group.create_task(self._ask(org_id, plan, key, answer)) for key, answer in waiting]
        answers = [task.result() for task in asked]
        limits = [a for a in answers if isinstance(a, LimitReached)]
        async with self._units(org_id) as unit:
            if not await unit.store.is_judging(run_id, judge_run):
                return
            await unit.store.save_verdicts(judge_run, [a for a in answers if isinstance(a, Verdict)])
            if not limits:
                await unit.jobs.add(JUDGE_JOB, {"run_id": str(run_id), "judge_run": judge_run}, org_id)
        if limits:
            await self._finish(org_id, run_id, judge_run, limits[0].message)

    async def give_up(self, org_id: UUID, run_id: UUID, judge_run: int) -> None:
        await self._finish(org_id, run_id, judge_run, "The app failed while judging these answers.")

    async def _ask(self, org_id: UUID, plan: str, item_id: UUID, item: ScoredAnswer) -> Verdict | LimitReached:
        answer, contexts = item.answer or "", item.contexts or []
        try:
            judgement = await self._model.structured(
                org_id=org_id, plan=plan, product=PRODUCT, system=INSTRUCTIONS,
                prompt=build_prompt(item.question, answer, contexts), schema=Judgement,
            )
        except Unavailable as e:
            return Verdict(item_id, error=e.message)
        except LimitReached as e:
            return e
        return Verdict(item_id, await asyncio.to_thread(verify, judgement, answer, contexts))

    async def _finish(self, org_id: UUID, run_id: UUID, judge_run: int, error: str | None = None) -> None:
        """Answers that were judged count, also when the round stopped early."""
        async with self._units(org_id) as unit:
            run, values = await unit.store.get(run_id), await unit.store.faithfulness(run_id)
            if run and not run.judged:
                error = error or await unit.store.last_judge_error(run_id)
        if run is None:
            return
        summary = dict(run.summary)
        if values:
            summary[FAITHFULNESS] = await asyncio.to_thread(share, values)
        async with self._units(org_id) as unit:
            await unit.store.finish_judging(run_id, judge_run, error, summary, headline(summary))
