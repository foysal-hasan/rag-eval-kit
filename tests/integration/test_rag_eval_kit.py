import asyncio
import json
from typing import Any

import httpx
import pytest

from foundation.domain.errors import LimitReached, Unavailable
from foundation.domain.plans import PLANS
from foundation.infrastructure.jobs import MAX_ATTEMPTS
from tests.conftest import World

pytestmark = [pytest.mark.anyio, pytest.mark.integration]
BASE = "/api/v1/rag-eval-kit"
QUESTION = {"id": "q1", "question": "When?", "evidence": [{"doc": "a.md", "quote": "on Monday"}]}
COMPARISON = {
    "docs": {"a.md": "We open on Monday."}, "questions_jsonl": json.dumps(QUESTION), "strategies": ["fixed:60"]
}


def answers(count: int) -> str:
    return "\n".join(json.dumps({"id": i, "answer": f"Room {i}.", "contexts": [f"Room {i}."]}) for i in range(count))


def verdict(quote: str, evidence: str) -> dict[str, Any]:
    return {"claims": [{"answer_quote": quote, "verdict": "supported", "context_quote": evidence}]}


async def run(world: World, client: httpx.AsyncClient, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
    response = await client.post(f"{BASE}/{path}", json=body)
    assert response.status_code == 202 and response.json()["status"] == "working", response.text
    await world.work()
    return (await client.get(f"{BASE}/runs/{response.json()['id']}")).json()


async def test_compare_strategies(world: World) -> None:
    client = await world.sign_up("sam@example.com")
    saved = await run(world, client, "comparisons/sample")
    url = f"{BASE}/runs/{saved['id']}"
    assert (saved["status"], saved["items"], saved["created_by"]) == ("ready", 12, "sam@example.com")
    assert saved["comparison"]["strategies"][0]["name"] == "sentence:60"
    assert "100% of the evidence" in saved["headline"]
    items = (await client.get(f"{url}/items")).json()
    assert set(items[0]["question"]["scores"]) == {s["name"] for s in saved["comparison"]["strategies"]}
    assert items[0]["question"]["top"] and items[0]["answer"] is None
    assert (await client.post(f"{url}/judge")).status_code == 409
    assert (await client.get(f"{BASE}/runs")).json()[0]["id"] == saved["id"]
    async with world.services.database.transaction() as db:
        org = (await (await db.execute("SELECT id FROM organizations")).fetchone())["id"]
    async with world.services.database.transaction(org) as db:
        row = await (await db.execute("SELECT upload FROM rag_eval_kit_runs")).fetchone()
    assert row["upload"] is None
    assert (await client.delete(url)).status_code == 204 and (await client.get(url)).status_code == 404


async def test_judging_checks_quotes_and_moves_weak_answers_up(world: World) -> None:
    client = await world.sign_up("sam@example.com")
    body = {"rows_jsonl": answers(2), "minimums": {"faithfulness": 0.9, "word_overlap": 0.9}}
    saved = await run(world, client, "scores", body)
    assert saved["below_minimum"] == ["faithfulness"] and saved["answers"] == 2
    url = f"{BASE}/runs/{saved['id']}"
    bad = {"claims": [{"answer_quote": "Room 1", "verdict": "not_in_context", "context_quote": ""},
                      {"answer_quote": "Room 1", "verdict": "supported", "context_quote": "Room 7"}]}
    world.model.answers = [verdict("Room 0", "Room 0"), bad]
    started = await asyncio.gather(*(client.post(f"{url}/judge") for _ in range(3)))
    assert sorted(r.status_code for r in started) == [202, 409, 409]
    await world.work()
    after = (await client.get(url)).json()
    assert (after["judge_status"], after["judged"], after["judge_by"]) == ("ready", 2, "sam@example.com")
    assert after["summary"]["faithfulness"]["mean"] == 0.5 and "faithfulness 50%" in after["headline"]
    first = (await client.get(f"{url}/items")).json()[0]
    assert first["answer"]["id"] == "1" and "not in the context" in first["judgement"]["claims"][1]["problem"]
    assert (await client.post(f"{url}/judge")).status_code == 409  # Nothing is left to judge.


async def test_without_ai_the_scores_stay_and_judging_can_continue(world: World) -> None:
    client = await world.sign_up("sam@example.com")
    saved = await run(world, client, "scores", {"rows_jsonl": answers(7)})
    url = f"{BASE}/runs/{saved['id']}"
    await client.post(f"{url}/judge")
    await world.work()
    after = (await client.get(url)).json()
    assert after["judge_status"] == "failed" and "not switched on" in after["judge_error"]
    assert after["summary"] == saved["summary"] and after["judged"] == 0
    good = [verdict(f"Room {i}", f"Room {i}") for i in range(7)]
    world.model.answers = [good[0], Unavailable("The AI service is busy."), *good[2:5], LimitReached("Limit."), good[6]]
    await client.post(f"{url}/judge")
    await world.work()
    after = (await client.get(url)).json()
    assert (after["judge_status"], after["judge_error"], after["judged"]) == ("failed", "Limit.", 5)
    assert after["summary"]["faithfulness"]["n"] == 5
    errors = [i["judge_error"] for i in (await client.get(f"{url}/items")).json()]
    assert errors.count("The AI service is busy.") == 1
    world.model.answers = [good[1], good[5]]
    await client.post(f"{url}/judge")
    await world.work()
    after = (await client.get(url)).json()
    assert (after["judge_status"], after["judge_error"], after["judged"]) == ("ready", None, 7)


async def test_bad_input_says_why(world: World) -> None:
    client = await world.sign_up("sam@example.com")
    for path, body, reason in (
        ("scores", {"rows_jsonl": "nope"}, "line 1: it is not valid JSON"),
        ("comparisons", COMPARISON | {"docs": {"b.md": "x"}}, "evidence was not found"),
    ):
        saved = await run(world, client, path, body)
        assert saved["status"] == "failed" and reason in saved["error"] and saved["items"] == 0
    assert (await client.post(f"{BASE}/runs/{saved['id']}/judge")).status_code == 409
    bad: list[tuple[str, dict[str, Any]]] = [
        ("scores", {"rows_jsonl": " \n"}), ("scores", {"rows_jsonl": "{}", "k": 0}), ("scores", {"rows_jsonl": "\x00"}),
        ("scores", {"rows_jsonl": "{}", "minimums": {"speed": 1}}),
        ("scores", {"rows_jsonl": "{}", "minimums": {"recall": 2}}),
        ("comparisons", COMPARISON | {"strategies": ["magic:50"]}), ("comparisons", COMPARISON | {"docs": {}}),
        ("comparisons", COMPARISON | {"strategies": ["fixed:60"] * 13}),
        ("comparisons", COMPARISON | {"docs": {"a\x00": "x"}}),
    ]
    for path, body in bad:
        assert (await client.post(f"{BASE}/{path}", json=body)).status_code == 422, str(body)


async def test_customers_cannot_reach_each_other(world: World) -> None:
    ann, bob = await world.sign_up("ann@example.com"), await world.sign_up("bob@example.com")
    url = f"{BASE}/runs/{(await run(world, ann, 'scores/sample'))['id']}"
    attempts = [bob.get(url), bob.get(f"{url}/items"), bob.post(f"{url}/judge"), bob.delete(url)]
    assert [r.status_code for r in await asyncio.gather(*attempts)] == [404] * len(attempts)
    assert (await bob.get(f"{BASE}/runs")).json() == []


async def test_the_database_itself_separates_customers(world: World) -> None:
    await run(world, await world.sign_up("sam@example.com"), "scores/sample")
    async with world.services.database.transaction() as db:
        org = (await (await db.execute("SELECT id FROM organizations")).fetchone())["id"]
    for scope, counts in ((None, (0, 0)), (org, (1, 3))):
        async with world.services.database.transaction(scope) as db:
            for table, n in zip(("rag_eval_kit_runs", "rag_eval_kit_items"), counts, strict=True):
                assert (await (await db.execute(f"SELECT count(*) AS n FROM {table}")).fetchone())["n"] == n


async def test_paging_and_plan_limit(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    client = await world.sign_up("sam@example.com")
    monkeypatch.setitem(PLANS, "free", PLANS["free"].__class__(**{**vars(PLANS["free"]), "storage_items": 11}))
    many = await asyncio.gather(*(client.post(f"{BASE}/scores", json={"rows_jsonl": answers(5)}) for _ in range(4)))
    assert sorted(r.status_code for r in many) == [202, 202, 402, 402]
    await world.work()
    runs = (await client.get(f"{BASE}/runs?limit=1")).json()
    runs += (await client.get(f"{BASE}/runs?limit=2&before={runs[0]['id']}")).json()
    assert len({r["id"] for r in runs}) == 2
    url, seen, after = f"{BASE}/runs/{runs[0]['id']}/items?limit=2", [], ""
    while page := (await client.get(url + after)).json():
        seen += [i["answer"]["id"] for i in page]
        after = f"&after={page[-1]['id']}"
    assert sorted(seen) == ["0", "1", "2", "3", "4"]


async def test_a_stale_job_changes_nothing_and_a_failing_one_is_reported(world: World) -> None:
    client = await world.sign_up("sam@example.com")
    saved = await run(world, client, "scores", {"rows_jsonl": answers(1)})
    url = f"{BASE}/runs/{saved['id']}"
    world.model.answers = [RuntimeError("bug")] * MAX_ATTEMPTS
    await client.post(f"{url}/judge")
    for _ in range(MAX_ATTEMPTS):
        assert await world.worker.run_one()
        async with world.services.database.transaction() as db:
            await db.execute("UPDATE jobs SET run_at = now() WHERE failed_at IS NULL")
    after = (await client.get(url)).json()
    assert after["judge_status"] == "failed" and "app failed" in after["judge_error"]
    world.model.answers = [verdict("Room 0", "Room 0")]
    async with world.services.database.transaction() as db:
        await db.execute("UPDATE jobs SET failed_at = NULL, run_at = now(), attempts = 0")
    await world.work()
    assert (await client.get(url)).json()["judged"] == 0 and len(world.model.prompts) == MAX_ATTEMPTS
