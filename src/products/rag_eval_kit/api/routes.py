"""HTTP routes. They translate between JSON and the use cases, and nothing else."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Query

from foundation.api.dependencies import PrincipalDep
from products.rag_eval_kit.application.evaluating import Evaluating
from products.rag_eval_kit.application.judging import Judging
from products.rag_eval_kit.domain.runs import Kind, NewRun

from .schemas import ComparisonIn, ItemOut, RunInfoOut, RunOut, ScoresIn

Limit = Annotated[int, Query(ge=1, le=100)]
Before = Annotated[UUID | None, Query(description="Return runs older than this id")]
After = Annotated[UUID | None, Query(description="Return the items that follow this id")]


def build_router(evaluating: Evaluating, judging: Judging, samples: Mapping[Kind, NewRun]) -> APIRouter:
    router = APIRouter(tags=["RAG eval kit"])

    async def start(who: PrincipalDep, run: NewRun) -> RunOut:
        return RunOut.of(await evaluating.start(who.org_id, run, who.actor))

    @router.post("/comparisons", status_code=202)
    async def compare_strategies(body: ComparisonIn, who: PrincipalDep) -> RunOut:
        """Compare ways to split your documents into chunks. It is calculated in the background: read the run
        until its status is no longer `working`."""
        return await start(who, body.run())

    @router.post("/comparisons/sample", status_code=202)
    async def compare_sample(who: PrincipalDep) -> RunOut:
        """The handbook of an invented company, to try the product with."""
        return await start(who, samples[Kind.COMPARISON])

    @router.post("/scores", status_code=202)
    async def score_output(body: ScoresIn, who: PrincipalDep) -> RunOut:
        """Score what your own system retrieved and answered. It is calculated in the background."""
        return await start(who, body.run())

    @router.post("/scores/sample", status_code=202)
    async def score_sample(who: PrincipalDep) -> RunOut:
        """Three invented answers, to try the product with."""
        return await start(who, samples[Kind.SCORES])

    @router.get("/runs")
    async def list_runs(who: PrincipalDep, before: Before = None, limit: Limit = 50) -> list[RunInfoOut]:
        """Runs of your organization, newest first."""
        return [RunInfoOut.model_validate(r) for r in await evaluating.list(who.org_id, before, limit)]

    @router.get("/runs/{run_id}")
    async def get_run(run_id: UUID, who: PrincipalDep) -> RunOut:
        """The results of a run, each with its 95% interval."""
        return RunOut.of(await evaluating.get(who.org_id, run_id))

    @router.get("/runs/{run_id}/items")
    async def list_items(run_id: UUID, who: PrincipalDep, after: After = None, limit: Limit = 25) -> list[ItemOut]:
        """Questions or answers, the weakest first."""
        return [ItemOut.model_validate(i) for i in await evaluating.items(who.org_id, run_id, after, limit)]

    @router.post("/runs/{run_id}/judge", status_code=202)
    async def judge_answers(run_id: UUID, who: PrincipalDep) -> RunOut:
        """Sends questions, answers and contexts to the AI, which judges whether each answer is supported.
        Read the run until `judge_status` is no longer `working`."""
        return RunOut.of(await judging.start(who.org_id, run_id, who.actor))

    @router.delete("/runs/{run_id}", status_code=204)
    async def delete_run(run_id: UUID, who: PrincipalDep) -> None:
        """Deletes the run with its questions, answers and judgements."""
        await evaluating.delete(who.org_id, run_id)

    return router
