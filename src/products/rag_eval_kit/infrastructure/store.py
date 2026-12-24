"""Runs in Postgres. Every query names the organization, and row-level security enforces it again."""

from __future__ import annotations

import builtins
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from uuid import UUID

from psycopg.types.json import Jsonb
from pydantic import BaseModel

from foundation.infrastructure.database import Database, Row
from foundation.infrastructure.jobs import PostgresJobs
from foundation.infrastructure.organization_store import OrganizationStore
from products.rag_eval_kit.application.ports import Verdict
from products.rag_eval_kit.domain.comparison import ComparedQuestion, Comparison
from products.rag_eval_kit.domain.faithfulness import CheckedJudgement
from products.rag_eval_kit.domain.metrics import Stat
from products.rag_eval_kit.domain.runs import (
    Item,
    JudgeStatus,
    Kind,
    NewRun,
    Outcome,
    Run,
    RunInfo,
    RunSettings,
    Status,
    Upload,
)
from products.rag_eval_kit.domain.scoring import ScoredAnswer

INFO = "id, kind, name, status, items, headline, created_by, created_at"
DETAILS = """settings, error, summary, comparison, judge_status, judge_run, judge_error, judge_by, answers,
    (SELECT count(*) FROM rag_eval_kit_items i
     WHERE i.org_id = r.org_id AND i.run_id = r.id AND i.judgement IS NOT NULL) AS judged"""


class PostgresRuns(OrganizationStore):
    async def lock(self) -> None:
        await self._one("SELECT pg_advisory_xact_lock(hashtextextended('rag_eval_kit:' || %(org)s::text, 0))")

    async def item_count(self) -> int:
        row = await self._one("SELECT coalesce(sum(items), 0)::int AS n FROM rag_eval_kit_runs WHERE org_id = %(org)s")
        return row["n"] if row else 0

    async def add(self, run: NewRun, items: int, actor: str) -> UUID:
        row = await self._one(
            """INSERT INTO rag_eval_kit_runs (org_id, kind, name, settings, upload, items, created_by)
               VALUES (%(org)s, %(kind)s, %(name)s, %(settings)s, %(upload)s, %(items)s, %(actor)s) RETURNING id""",
            kind=run.kind.value, name=run.name, settings=_json(run.settings), upload=_json(run.upload), items=items,
            actor=actor,
        )
        assert row is not None  # noqa: S101
        return row["id"]

    async def get(self, run_id: UUID) -> Run | None:
        row = await self._one(
            f"SELECT {INFO}, {DETAILS} FROM rag_eval_kit_runs r WHERE org_id = %(org)s AND id = %(id)s",  # noqa: S608
            id=run_id,
        )
        if row is None:
            return None
        values: Row = _typed(row) | {
            "settings": RunSettings.model_validate(row["settings"]),
            "summary": {name: Stat.model_validate(s) for name, s in row["summary"].items()},
            "comparison": Comparison.model_validate(row["comparison"]) if row["comparison"] else None,
            "judge_status": JudgeStatus(row["judge_status"]),
        }
        return Run(**values)

    async def list(self, before: UUID | None, limit: int) -> builtins.list[RunInfo]:
        older = " AND id < %(before)s" if before else ""
        rows = await self._all(
            f"""SELECT {INFO} FROM rag_eval_kit_runs WHERE org_id = %(org)s{older}
                ORDER BY id DESC LIMIT %(limit)s""",  # noqa: S608
            before=before, limit=limit,
        )
        return [RunInfo(**_typed(r)) for r in rows]

    async def items(self, run_id: UUID, after: UUID | None, limit: int) -> builtins.list[Item]:
        following = """ AND (weakness, id) > (SELECT weakness, id FROM rag_eval_kit_items
                                              WHERE org_id = %(org)s AND run_id = %(run)s AND id = %(after)s)"""
        rows = await self._all(
            f"""SELECT i.id, r.kind, i.data, i.judgement, i.judge_error
                FROM rag_eval_kit_items i JOIN rag_eval_kit_runs r ON r.id = i.run_id AND r.org_id = i.org_id
                WHERE i.id IN (SELECT id FROM rag_eval_kit_items
                               WHERE org_id = %(org)s AND run_id = %(run)s{following if after else ""}
                               ORDER BY weakness, id LIMIT %(limit)s)
                ORDER BY i.weakness, i.id""",  # noqa: S608
            run=run_id, after=after, limit=limit,
        )
        return [_item(r) for r in rows]

    async def delete(self, run_id: UUID) -> bool:
        return await self._changed("DELETE FROM rag_eval_kit_runs WHERE org_id = %(org)s AND id = %(id)s", id=run_id)

    async def pending(self, run_id: UUID) -> NewRun | None:
        row = await self._one(
            """SELECT kind, name, settings, upload FROM rag_eval_kit_runs
               WHERE org_id = %(org)s AND id = %(id)s AND status = 'working'""",
            id=run_id,
        )
        if row is None:
            return None
        settings, upload = RunSettings.model_validate(row["settings"]), Upload.model_validate(row["upload"])
        return NewRun(Kind(row["kind"]), row["name"], settings, upload)

    async def save_outcome(self, run_id: UUID, outcome: Outcome) -> bool:
        answers = [i for _, i in outcome.items if isinstance(i, ScoredAnswer) and i.answer is not None]
        saved = await self._changed(
            """UPDATE rag_eval_kit_runs SET status = 'ready', upload = NULL, headline = %(headline)s,
               summary = %(summary)s, comparison = %(comparison)s, items = %(items)s, answers = %(answers)s
               WHERE org_id = %(org)s AND id = %(id)s AND status = 'working'""",
            id=run_id, headline=outcome.headline, summary=_stats(outcome.summary), items=len(outcome.items),
            comparison=_json(outcome.comparison) if outcome.comparison else None, answers=len(answers),
        )
        if saved:
            async with self._db.cursor() as cursor:
                await cursor.executemany(
                    "INSERT INTO rag_eval_kit_items (org_id, run_id, weakness, data) VALUES (%s, %s, %s, %s)",
                    [(self._org, run_id, weakness, _json(item)) for weakness, item in outcome.items],
                )
        return saved

    async def save_failure(self, run_id: UUID, error: str) -> bool:
        return await self._changed(
            """UPDATE rag_eval_kit_runs SET status = 'failed', upload = NULL, items = 0, error = %(error)s
               WHERE org_id = %(org)s AND id = %(id)s AND status = 'working'""",
            id=run_id, error=error,
        )

    # Judging

    async def start_judging(self, run_id: UUID, actor: str) -> int | None:
        row = await self._one(
            """UPDATE rag_eval_kit_runs SET judge_status = 'working', judge_run = judge_run + 1, judge_error = NULL,
               judge_by = %(actor)s
               WHERE org_id = %(org)s AND id = %(id)s AND status = 'ready' AND judge_status <> 'working'
               RETURNING judge_run""",
            id=run_id, actor=actor,
        )
        return row["judge_run"] if row else None

    async def is_judging(self, run_id: UUID, judge_run: int) -> bool:
        return await self._one(
            """SELECT 1 FROM rag_eval_kit_runs WHERE org_id = %(org)s AND id = %(id)s AND judge_run = %(run)s
               AND judge_status = 'working' FOR UPDATE""",
            id=run_id, run=judge_run,
        ) is not None

    async def unjudged(self, run_id: UUID, judge_run: int, limit: int) -> builtins.list[tuple[UUID, ScoredAnswer]]:
        rows = await self._all(
            """SELECT id, data FROM rag_eval_kit_items
               WHERE org_id = %(org)s AND run_id = %(id)s AND judgement IS NULL AND judge_run < %(run)s
                 AND data ->> 'answer' IS NOT NULL
               ORDER BY weakness, id LIMIT %(limit)s""",
            id=run_id, run=judge_run, limit=limit,
        )
        return [(r["id"], ScoredAnswer.model_validate(r["data"])) for r in rows]

    async def save_verdicts(self, judge_run: int, verdicts: Sequence[Verdict]) -> None:
        for verdict in verdicts:
            judgement = verdict.judgement
            await self._changed(
                """UPDATE rag_eval_kit_items SET judgement = %(judgement)s, judge_error = %(error)s,
                   judge_run = %(run)s, weakness = least(weakness, %(faithfulness)s::float8)
                   WHERE org_id = %(org)s AND id = %(id)s AND judgement IS NULL""",
                id=verdict.item_id, run=judge_run, judgement=_json(judgement) if judgement else None,
                error=verdict.error, faithfulness=judgement.faithfulness if judgement else None,
            )

    async def faithfulness(self, run_id: UUID) -> builtins.list[float]:
        rows = await self._all(
            """SELECT (judgement ->> 'faithfulness')::float8 AS value FROM rag_eval_kit_items
               WHERE org_id = %(org)s AND run_id = %(id)s AND judgement ->> 'faithfulness' IS NOT NULL ORDER BY id""",
            id=run_id,
        )
        return [r["value"] for r in rows]

    async def last_judge_error(self, run_id: UUID) -> str | None:
        row = await self._one(
            """SELECT judge_error FROM rag_eval_kit_items WHERE org_id = %(org)s AND run_id = %(id)s
               AND judge_error IS NOT NULL ORDER BY judge_run DESC LIMIT 1""",
            id=run_id,
        )
        return row["judge_error"] if row else None

    async def finish_judging(
        self, run_id: UUID, judge_run: int, error: str | None, summary: Mapping[str, Stat], headline: str
    ) -> bool:
        return await self._changed(
            """UPDATE rag_eval_kit_runs SET judge_status = %(status)s, judge_error = %(error)s,
               summary = %(summary)s, headline = %(headline)s
               WHERE org_id = %(org)s AND id = %(id)s AND judge_run = %(run)s AND judge_status = 'working'""",
            id=run_id, run=judge_run, status="failed" if error else "ready", error=error, summary=_stats(summary),
            headline=headline,
        )


def _json(value: BaseModel) -> Jsonb:
    return Jsonb(value.model_dump(mode="json"))


def _stats(summary: Mapping[str, Stat]) -> Jsonb:
    return Jsonb({name: s.model_dump() for name, s in summary.items()})


def _typed(row: Row) -> Row:
    return row | {"kind": Kind(row["kind"]), "status": Status(row["status"])}


def _item(row: Row) -> Item:
    compared = row["kind"] == Kind.COMPARISON
    return Item(
        id=row["id"],
        question=ComparedQuestion.model_validate(row["data"]) if compared else None,
        answer=None if compared else ScoredAnswer.model_validate(row["data"]),
        judgement=CheckedJudgement.model_validate(row["judgement"]) if row["judgement"] else None,
        judge_error=row["judge_error"],
    )


@dataclass(frozen=True)
class RunSession:
    store: PostgresRuns
    jobs: PostgresJobs


class PostgresRunUnits:
    def __init__(self, database: Database):
        self._database = database

    @asynccontextmanager
    async def __call__(self, org_id: UUID) -> AsyncIterator[RunSession]:
        async with self._database.transaction(org_id) as connection:
            yield RunSession(PostgresRuns(connection, org_id), PostgresJobs(connection))
