import json
import time
from itertools import pairwise
from math import log2
from typing import Any

import pytest

from foundation.domain.errors import InvalidInput
from products.rag_eval_kit.application.evaluating import calculate
from products.rag_eval_kit.domain.chunking import parse_strategy, split
from products.rag_eval_kit.domain.comparison import (
    Place,
    Question,
    Source,
    compare,
    coverage,
    parse_questions,
    relevant,
    within_budget,
)
from products.rag_eval_kit.domain.faithfulness import Claim, Judgement, build_prompt, contains, screen, verify
from products.rag_eval_kit.domain.metrics import (
    ndcg_at_k,
    percent,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    share,
    stat,
)
from products.rag_eval_kit.domain.runs import Kind, Measure, below_minimum
from products.rag_eval_kit.domain.scoring import score
from products.rag_eval_kit.module import load_samples

SAMPLES = load_samples()
DOCS = SAMPLES[Kind.COMPARISON].upload.docs
WORDS = " ".join(f"w{i}" for i in range(40))


def lines(*rows: dict[str, Any]) -> str:
    return "\n".join(json.dumps(r) for r in rows)


def test_metrics_by_hand() -> None:
    gains, ranked = {"a": 2.0, "b": 1.0}, ["x", "b", "a"]
    assert recall_at_k(ranked, gains, 2) == 0.5 and precision_at_k(["a"], gains, 5) == 0.2
    assert reciprocal_rank(ranked, gains) == 0.5 and reciprocal_rank(["x"], gains) == 0
    assert ndcg_at_k(ranked, gains, 3) == pytest.approx((1 / log2(3) + 2 / 2) / (2 + 1 / log2(3)))
    assert ndcg_at_k(["a", "a", "a"], {"a": 1.0}, 3) == 1


def test_a_perfect_small_sample_is_not_certain() -> None:
    assert share([1.0] * 3).low == pytest.approx(0.44, abs=0.01) and share([1.0] * 3).high == 1
    assert share([0.0] * 50).high == pytest.approx(0.07, abs=0.01)
    half = share([0, 1] * 20)
    assert (round(half.low, 2), half.mean, round(half.high, 2)) == (0.35, 0.5, 0.65)
    assert (percent(0.996), percent(1), percent(0.004)) == ("99%", "100%", "0%")


def test_intervals() -> None:
    assert (stat([1.0] * 5).low, stat([1.0] * 5).high) == (1, 1)
    wide = stat([0, 1] * 20)
    assert 0.3 < wide.low < 0.5 < wide.high < 0.7 and stat([0.4]).low == 0.4


@pytest.mark.parametrize("name", ["fixed:20:5", "sentence:20", "section:30"])
def test_chunks_hold_every_word_and_respect_the_size(name: str) -> None:
    strategy, text = parse_strategy(name), DOCS["leave.md"]
    chunks = split("d", text, strategy)
    covered = {i for c in chunks for i in range(c.start, c.end)}
    assert all(i in covered for i, letter in enumerate(text) if not letter.isspace())
    assert all(len(c.text.split()) <= strategy.size and text[c.start : c.end] == c.text for c in chunks)
    assert all(a.start < b.start and a.end < b.end for a, b in pairwise(chunks))


def test_strategies_are_checked() -> None:
    assert split("d", "  \n", parse_strategy("sentence:20")) == []
    for bad in ("fixed", "fixed:20:20", "sentence:20:5", "magic:50", "fixed:x", "fixed:5", "fixed:20:-1", ""):
        with pytest.raises(InvalidInput):
            parse_strategy(bad)


def test_the_last_chunk_is_cut_to_the_budget() -> None:
    places = within_budget(split("d", WORDS, parse_strategy("fixed:20")), 25)
    assert sum(len(WORDS[p.start : p.end].split()) for p in places) == 25
    assert coverage([Place("d", 0, 10)], [Place("d", 0, 5), Place("d", 3, 6), Place("e", 0, 10)]) == 0.6


def test_evidence_in_two_neighbouring_chunks_is_found_completely() -> None:
    chunks = split("d", WORDS, parse_strategy("fixed:10"))
    across = Source("d", WORDS).find("w8 w9 w10 w11")
    assert across and coverage([across], within_budget(chunks, 20)) == 1
    assert coverage([across], within_budget(chunks, 11)) < 0.8


def test_relevant_chunks_hold_half_or_the_most_of_a_quote() -> None:
    chunks = {"d": split("d", WORDS, parse_strategy("fixed:10"))}
    source = Source("d", WORDS)
    inside, across = source.find("w12 w13"), source.find("w8 w9 w10 w11 w12 w13")
    assert inside and across
    assert relevant([inside], chunks) == {"d#1"} and relevant([across], chunks) == {"d#1"}


def test_quotes_must_exist() -> None:
    source = Source("d", " x a\n\tbc")
    assert source.find("a  b") == Place("d", 3, 7) and source.find("c") == Place("d", 7, 8)
    assert source.find("a c") is None and source.find(" ") is None and Source("d", "").find("a") is None
    good = {"id": 0, "question": "q", "evidence": [{"doc": "a.md", "quote": "hello"}]}
    assert parse_questions(lines(good), {"a.md": "hello world"})[0].id == "0"
    for evidence in ([{"doc": "a.md", "quote": "bye"}], [{"doc": "b.md", "quote": "hello"}], ["x"], [], None, [{}]):
        with pytest.raises(InvalidInput, match="evidence was not found"):
            parse_questions(lines(good | {"evidence": evidence}), {"a.md": "hello world"})


def test_the_sample_comparison_gives_the_known_report() -> None:
    result = calculate(SAMPLES[Kind.COMPARISON])
    assert result.comparison is not None and not result.comparison.clear_winner
    rows = [
        (s.name, *(round(s.summary[m].mean, 2) for m in ("recall_budget", "recall_k", "mrr", "ndcg")),
         round(s.summary["words_k"].mean))
        for s in result.comparison.strategies
    ]
    for s in result.comparison.strategies:
        found = s.summary["recall_budget"]
        print(f"{s.name}: {found.mean:.0%} of the evidence, {found.low:.0%} to {found.high:.0%}")
    assert rows == [
        ("sentence:60", 1.0, 1.0, 1.0, 1.0, 143), ("fixed:60", 0.98, 1.0, 1.0, 1.0, 156),
        ("section:150", 0.92, 0.92, 0.94, 0.92, 130), ("fixed:150:30", 0.68, 1.0, 1.0, 1.0, 318),
        ("sentence:150", 0.63, 1.0, 0.94, 0.96, 290),
    ]
    assert result.comparison.strategies[0].gap_to_best is None and result.comparison.strategies[1].gap_to_best


def test_a_comparison_has_limits() -> None:
    question = Question("1", "w1", [Place("d", 0, 2)])
    with pytest.raises(InvalidInput, match="more than 10,000 chunks"):
        compare({"d": "w " * 100_001}, [question], [parse_strategy("fixed:10")], 3, 100)
    with pytest.raises(InvalidInput, match="no text"):
        compare({"d": " "}, [question], [parse_strategy("fixed:10")], 3, 100)
    with pytest.raises(InvalidInput, match="more than 500"):
        parse_questions(lines(*({"id": i} for i in range(501))), {})


def test_a_few_questions_never_give_a_clear_winner() -> None:
    docs = {"a.md": "".join(f"Topic{i} costs {i} euros. " + "filler " * 30 for i in range(12))}
    ways = [parse_strategy("sentence:10"), parse_strategy("fixed:200")]
    for count, clear in ((1, False), (5, False), (12, True)):
        rows = [{"id": i, "question": f"Topic{i}?", "evidence": [{"doc": "a.md", "quote": f"costs {i} euros"}]}
                for i in range(12 - count, 12)]
        result, _ = compare(docs, parse_questions(lines(*rows), docs), ways, 3, 10)
        gap = result.strategies[1].gap_to_best
        assert gap and gap.low > 0 and result.clear_winner is clear, count


def test_hostile_input_is_refused_or_read_quickly() -> None:
    started = time.perf_counter()
    assert Source("d", "a " * 2_000_000).find("a " * 9_000 + "b") is None
    assert not contains("a " * 50_000, "x " + "a " * 9_000 + "b")
    for text, name in (("w " * 20_000, "fixed:5000:4999"), ("w " * 2_000_000, "fixed:5000:4999"),
                       ("w " * 9_000 * 2, "fixed:5000:4998")):
        with pytest.raises(InvalidInput, match=r"more than 10,000 chunks|repeats too many words"):
            compare({"d": text}, [Question("1", "w", [Place("d", 0, 1)])], [parse_strategy(name)], 3, 100)
    with pytest.raises(InvalidInput, match="more than 10,000 chunks"):
        split("d", "# a\n" * 20_000, parse_strategy("section:10"))
    assert time.perf_counter() - started < 20


def test_the_sample_scores_flag_a_wrong_number() -> None:
    summary, answers = score(SAMPLES[Kind.SCORES].upload.rows, 3)
    by_id = {a.id: a for a in answers}
    assert by_id["r2"].sentences[0].missing_numbers == ["180"] and by_id["r2"].missed == ["expenses-3"]
    assert by_id["r3"].recall == 0 and answers[0].id == "r3"
    means = [round(summary[m].mean, 2) for m in ("recall", "precision", "mrr", "ndcg", "word_overlap")]
    assert means == [0.5, 0.22, 0.5, 0.49, 0.62]
    assert below_minimum({Measure.RECALL: 0.5, Measure.MRR: 0.6, Measure.FAITHFULNESS: 0}, summary) == [
        Measure.MRR, Measure.FAITHFULNESS  # What was not measured has not passed.
    ]
    assert screen("", ["x"]) == (None, [])
    assert screen("It costs 1000 euros.", ["It costs 1,000 euros."])[1][0].missing_numbers == []
    assert screen("It costs 1.5 or 15 euros.", ["It costs 1,000.5 euros."])[1][0].missing_numbers == ["1.5", "15"]


def test_recorded_output_is_checked() -> None:
    row = {"id": 1, "retrieved": ["a", 2], "relevant": {"2": 1, "b": 0}}
    assert score(lines(row), 1)[1][0].missed == ["2"]
    bad: list[dict[str, Any]] = [
        {"relevant": "abc"}, {"retrieved": "abc"}, {"relevant": {"a": "x"}}, {"relevant": {"a": True}},
        {"relevant": {"a": 1e6}}, {"relevant": []}, {"id": None}, {"id": True}, {"question": 5},
        {"answer": 5, "contexts": []}, {"answer": "a", "contexts": "b"}, {"answer": "a", "contexts": [5]},
        {"answer": "a", "contexts": ["x" * 100_001]},
    ]
    for change in bad:
        with pytest.raises(InvalidInput):
            score(lines(row | change), 3)
    for text in ("", "nope", "[]", lines(row, row), '{"id":1,"retrieved":["a"],"relevant":{"a":1e999}}'):
        with pytest.raises(InvalidInput):
            score(text, 3)


def claim(quote: str, verdict: Any = "supported", evidence: str = "") -> Claim:
    return Claim(answer_quote=quote, verdict=verdict, context_quote=evidence)


def test_the_judge_cannot_invent_evidence() -> None:
    answer, contexts = "The sky is blue. The grass is red.", ["A blue  sky."]
    claims = [claim("sky is blue", evidence="blue sky"), claim("grass is red", evidence="red grass everywhere")]
    checked = verify(Judgement(claims=claims), answer, contexts)
    assert checked.faithfulness == 1 and checked.unjudged == ["The grass is red."]
    assert checked.claims[1].problem == "the quoted evidence is not in the context"
    ghost = verify(Judgement(claims=[claim("cats fly", "not_in_context")]), answer, contexts)
    assert ghost.faithfulness is None and "not in the answer" in ghost.claims[0].problem
    denied = verify(Judgement(claims=[claim("sky is blue", "not_in_context")]), answer, contexts)
    assert denied.faithfulness == 0


def test_quotes_are_whole_words() -> None:
    assert contains("Up to 180 euros.", "180 euros") and not contains("Up to 1180 euros.", "180 euros")
    assert not contains("This is the end", "the") and not contains("a", "")
    assert '"question": "q"' in build_prompt("q", "a", ["c"])
