"""The coverage promise: Mondrian conformal bars, fitting, persistence and
the compiler's report."""
from __future__ import annotations

import pytest

from molecule.core import conformal
from molecule.core.conformal import (
    Calibration,
    active_calibration,
    calibration_key,
    category,
    gold_conformity,
    make_calibration,
    save,
)
from molecule.core.context import build_context
from molecule.core.retriever import score_chunks
from tests.conftest import make_config

HUNDRED = [i / 100 for i in range(1, 100)]        # n = 99 → ⌊0.1 · 100⌋ = rank 10


def test_bar_is_the_conformal_quantile():
    calibration = make_calibration({"high": HUNDRED}, "k", "labeled")
    assert calibration.bar(0.9, "high") == (pytest.approx(0.10), "high")
    assert calibration.bar(0.8, "high") == (pytest.approx(0.20), "high")


def test_each_category_has_its_own_bar():
    calibration = make_calibration({"high": [0.9] * 30, "medium": [0.3] * 30}, "k", "labeled")
    assert calibration.bar(0.9, "high")[0] == pytest.approx(0.9)
    assert calibration.bar(0.9, "medium")[0] == pytest.approx(0.3)


def test_a_thin_category_falls_back_to_all_questions_pooled():
    calibration = make_calibration({"high": HUNDRED, "medium": [0.5] * 3}, "k", "labeled")
    bar, used = calibration.bar(0.9, "medium")
    assert used == "pooled"
    assert bar is not None and bar < 0.5


def test_too_few_questions_cannot_support_a_promise():
    calibration = make_calibration({"high": [0.5] * 5}, "k", "labeled")
    assert calibration.bar(0.9, "high") == (None, "pooled")


def test_gold_conformity_is_relative_to_the_leader(ingested, cfg):
    scores = score_chunks("deployctl rollback", ingested._conn, cfg)
    leader = int(scores.order()[0])
    assert gold_conformity(scores, {leader}) == pytest.approx(1.0)
    assert gold_conformity(scores, {10_000}) == 0.0     # not a candidate at all


def test_category_is_the_leaders_relevance_label(ingested, cfg):
    assert category(score_chunks("deployctl rollback", ingested._conn, cfg), cfg) in {
        "high", "medium"}
    assert category(score_chunks("chocolate chip cookie recipe", ingested._conn, cfg),
                    cfg) == "low"


def test_store_calibration_wins_over_shipped_and_keys_must_match(ingested, cfg, monkeypatch):
    key = calibration_key(cfg)
    monkeypatch.setattr(conformal, "shipped_calibrations", lambda: {key: {"high": [0.1] * 50}})
    assert active_calibration(ingested._conn, cfg).source == "shipped"

    save(ingested._conn, make_calibration({"high": [0.3] * 50}, key, "labeled"))
    assert active_calibration(ingested._conn, cfg).source == "labeled"

    reweighted = make_config(cfg.db_path.parent.parent, keyword_weight=0.3)
    assert calibration_key(reweighted) != key        # a ranking setting changed
    assert active_calibration(ingested._conn, reweighted) is None


def _calibrate(mol, cfg, score: float, n: int = 40):
    save(mol._conn, make_calibration({"high": [score] * n, "medium": [score] * n},
                                     calibration_key(cfg), "labeled"))


def test_context_reports_a_kept_promise(ingested, cfg):
    _calibrate(ingested, cfg, 0.7)
    result = build_context("how do I roll back a release", ingested._conn, cfg, budget=1200)
    promise = result["promise"]
    assert promise["method"] == "conformal"
    assert promise["coverage"] == 0.9
    assert promise["kept"] is True
    assert promise["set"] and promise["set"][0] == result["items"][0]["id"]
    assert promise["category"] == result["confidence"]
    assert promise["calibration_questions"] == 80


def test_promise_not_kept_when_the_set_does_not_fit(ingested, cfg):
    _calibrate(ingested, cfg, 0.0)          # bar 0 → every candidate is in the set
    result = build_context("deploy rollback migrations logging", ingested._conn, cfg,
                           budget=100)
    promise = result["promise"]
    assert promise["kept"] is False
    assert promise["not_delivered"]
    assert result["tokens_used"] <= 100      # the budget is still a hard ceiling


def test_without_calibration_the_ratio_rule_applies(ingested, cfg):
    result = build_context("how do I roll back a release", ingested._conn, cfg)
    assert result["promise"]["method"] == "ratio"
    assert result["promise"]["kept"] is None


def test_coverage_zero_turns_the_promise_off(ingested, cfg):
    _calibrate(ingested, cfg, 0.7)
    result = build_context("how do I roll back a release", ingested._conn, cfg, coverage=0)
    assert result["promise"]["method"] == "ratio"


def test_low_confidence_promises_nothing(ingested, cfg):
    _calibrate(ingested, cfg, 0.7)
    result = build_context("chocolate chip cookie recipe", ingested._conn, cfg)
    assert result["confidence"] == "low"
    assert result["promise"]["method"] == "best-guess"
    assert result["promise"]["kept"] is False


def test_calibrate_from_labeled_questions(ingested, cfg):
    questions = [{"query": q, "answer": a} for q, a in [
        ("how do I ship to production", "deployctl ship"),
        ("how do I undo a release", "deployctl rollback"),
        ("how should a schema change be done", "expand and contract"),
        ("what format are logs in", "structured JSON"),
    ]] * 6
    result = ingested.calibrate(questions)
    assert "error" not in result, result
    assert result["source"] == "labeled"
    assert result["calibration_questions"] + result["skipped"]["flagged_low"] == 24
    assert active_calibration(ingested._conn, cfg).source == "labeled"


def test_calibrate_needs_enough_questions(ingested):
    result = ingested.calibrate([{"query": "how do I undo a release",
                                  "answer": "deployctl rollback"}])
    assert "error" in result


def test_calibrate_from_feedback_uses_useful_votes(ingested, cfg):
    scores = score_chunks("deployctl rollback", ingested._conn, cfg)
    target = scores.corpus.ids[int(scores.order()[0])]
    for i in range(25):
        ingested.feedback(target, True, f"how do I undo release number {i} with deployctl")
    result = ingested.calibrate()
    assert "error" not in result, result
    assert result["source"] == "feedback"


def test_calibration_reports_its_source():
    calibration = Calibration("k", {"high": (0.2, 0.4), "medium": (0.6,)}, "feedback")
    assert calibration.n == 3
    assert calibration.public() == {"source": "feedback", "calibration_questions": 3,
                                    "per_category": {"high": 2, "medium": 1}}
