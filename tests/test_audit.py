"""The promise audit: does the coverage promise hold on this store's questions?"""
from __future__ import annotations

import pytest

from molecule.core import audit
from molecule.core.conformal import calibration_key, make_calibration, save


def test_wilson_interval_brackets_the_rate():
    assert audit.wilson_interval(0, 0) == (0.0, 1.0)
    low, high = audit.wilson_interval(90, 100)
    assert low < 0.9 < high
    assert 0.82 < low < 0.84 and 0.94 < high < 0.95


def test_summary_verdicts(conn):
    assert audit.summary(conn)["verdict"] == "no observations yet"
    for i in range(5):
        audit.record(conn, "s", f"q{i}", "high", 0.9, True)
    assert audit.summary(conn)["verdict"].startswith("too few")
    for i in range(5, 40):
        audit.record(conn, "s", f"q{i}", "high", 0.9, True)
    summary = audit.summary(conn)
    assert summary["verdict"] == "holding"
    assert summary["observed_coverage"] == 1.0
    assert summary["by_category"]["high"]["observations"] == 40


def test_verdict_is_below_target_only_when_the_whole_interval_is(conn):
    for i in range(40):                       # 50% observed against 90% promised
        audit.record(conn, "s", f"q{i}", "medium", 0.9, i % 2 == 0)
    assert audit.summary(conn)["verdict"].startswith("below target")


def test_a_later_vote_can_turn_a_miss_into_a_hit_but_not_back(conn):
    audit.record(conn, "s", "q", "high", 0.9, False)
    audit.record(conn, "s", "q", "high", 0.9, True)
    audit.record(conn, "s", "q", "high", 0.9, False)
    assert audit.summary(conn)["covered"] == 1


@pytest.fixture
def promising(ingested, cfg):
    save(ingested._conn, make_calibration({"high": [0.7] * 40, "medium": [0.7] * 40},
                                          calibration_key(cfg), "labeled"))
    return ingested


def test_useful_vote_inside_the_promised_set_counts_as_covered(promising):
    query = "how do I roll back a release"
    result = promising.context(query)
    assert result["promise"]["method"] == "conformal"
    promising.feedback(result["promise"]["set"][0], True, query)
    observed = promising.stats()["promise_audit"]
    assert observed["observations"] == 1 and observed["covered"] == 1


def test_useful_vote_outside_the_set_is_a_miss(promising):
    query = "how do I roll back a release"
    result = promising.context(query)
    outside = next(cid for cid in promising._conn.execute(
        "SELECT chunk_id FROM chunks").fetchall() if cid[0] not in result["promise"]["set"])
    promising.feedback(outside[0], True, "  How do I roll back a RELEASE ")   # same question
    observed = promising.stats()["promise_audit"]
    assert observed["observations"] == 1 and observed["covered"] == 0


def test_votes_on_questions_never_asked_through_context_are_not_audited(promising):
    chunk = promising._conn.execute("SELECT chunk_id FROM chunks").fetchone()[0]
    promising.feedback(chunk, True, "a question that never went through context")
    assert promising.stats()["promise_audit"]["observations"] == 0


def test_doctor_reports_the_calibration_and_the_audit(promising):
    checks = {c["check"]: c for c in promising.doctor()["checks"]}
    assert checks["coverage calibration"]["detail"].startswith("labeled, 80 questions")
    assert checks["coverage promise holds in use"]["ok"]
