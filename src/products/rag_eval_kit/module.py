"""Connects the parts of the RAG eval kit and hands them to the service."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from uuid import UUID

from foundation.infrastructure.jobs import Job
from foundation.services import ProductModule, Services

from .api.routes import build_router
from .application.evaluating import EVALUATE_JOB, Evaluating
from .application.judging import JUDGE_JOB, PRODUCT, Judging
from .domain.runs import Kind, NewRun, RunSettings, Upload
from .infrastructure.store import PostgresRunUnits

DATA = Path(__file__).parent / "data"
STRATEGIES = ["fixed:60", "fixed:150:30", "sentence:60", "sentence:150", "section:150"]


def load_samples() -> Mapping[Kind, NewRun]:
    docs = {f.name: f.read_text(encoding="utf-8") for f in sorted((DATA / "docs").glob("*.md"))}
    questions = Upload(rows=(DATA / "questions.jsonl").read_text(encoding="utf-8"), docs=docs)
    answers = Upload(rows=(DATA / "run.jsonl").read_text(encoding="utf-8"))
    comparison = RunSettings(k=3, budget=100, strategies=STRATEGIES)
    return {
        Kind.COMPARISON: NewRun(Kind.COMPARISON, "Example handbook", comparison, questions),
        Kind.SCORES: NewRun(Kind.SCORES, "Example answers", RunSettings(k=3), answers),
    }


def create(services: Services) -> ProductModule:
    units = PostgresRunUnits(services.database)
    evaluating, judging = Evaluating(units), Judging(units, services.model)

    async def evaluate(job: Job) -> None:
        await evaluating.evaluate(*_target(job))

    async def evaluation_failed(job: Job) -> None:
        await evaluating.give_up(*_target(job))

    async def judge(job: Job) -> None:
        await judging.judge(*_target(job), job.payload["judge_run"])

    async def judging_failed(job: Job) -> None:
        await judging.give_up(*_target(job), job.payload["judge_run"])

    return ProductModule(
        slug=PRODUCT,
        name="RAG eval kit",
        summary="Measure what your document search finds and misses, and whether its answers stick to the sources.",
        router=build_router(evaluating, judging, load_samples()),
        jobs={EVALUATE_JOB: evaluate, JUDGE_JOB: judge},
        failed_jobs={EVALUATE_JOB: evaluation_failed, JUDGE_JOB: judging_failed},
    )


def _target(job: Job) -> tuple[UUID, UUID]:
    if job.org_id is None:
        raise ValueError(f"{job.kind} needs an organization")
    return job.org_id, UUID(job.payload["run_id"])
