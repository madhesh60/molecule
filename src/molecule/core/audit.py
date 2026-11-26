"""audit.py — does the coverage promise hold *here*?

A conformal guarantee is about questions like the calibration ones. Whether
this store's questions are like them is an empirical matter, so Molecule
checks, from the signal agents already send:

    mol_context(q) promises set S  →  later mol_feedback(c, useful=True, query=q)
    covered = (c ∈ S)

Each (session, question) is one observation; several useful chunks count as
covered if any was in the set — the same definition the calibration uses.
The running rate gets a Wilson score interval, and the verdict is only
"below target" when the whole 95% interval is under the promised coverage,
so a few unlucky questions never raise a false alarm.

The sample is what agents vote on, not a random draw of questions, so it is a
monitor, not a proof. When it says the promise is not holding, the fix is to
re-calibrate on this store's own votes: `molecule calibrate --from-feedback`.
"""
from __future__ import annotations

import math
import sqlite3

from molecule.db import utc_now_iso

_Z = 1.96            # 95% interval
MIN_OBSERVATIONS = 20


def record(
    conn: sqlite3.Connection, session: str, query: str, category: str,
    coverage: float, covered: bool,
) -> None:
    """One observation; a later useful vote can only turn a miss into a hit."""
    conn.execute(
        "INSERT INTO promise_audit (session_id, query, category, coverage, covered, ts) "
        "VALUES (?,?,?,?,?,?) ON CONFLICT(session_id, query) DO UPDATE SET "
        "covered = MAX(covered, excluded.covered), ts = excluded.ts",
        (session, query, category, coverage, int(covered), utc_now_iso()),
    )
    conn.commit()


def wilson_interval(hits: int, n: int) -> tuple[float, float]:
    """95% Wilson score interval for a binomial rate."""
    if n == 0:
        return 0.0, 1.0
    p = hits / n
    centre = p + _Z * _Z / (2 * n)
    spread = _Z * math.sqrt(p * (1 - p) / n + _Z * _Z / (4 * n * n))
    denominator = 1 + _Z * _Z / n
    return max(0.0, (centre - spread) / denominator), min(1.0, (centre + spread) / denominator)


def summary(conn: sqlite3.Connection) -> dict:
    """Observed coverage vs the promised one, with a verdict."""
    try:
        rows = conn.execute(
            "SELECT category, coverage, covered FROM promise_audit"
        ).fetchall()
    except sqlite3.OperationalError:
        rows = []
    n = len(rows)
    hits = sum(r["covered"] for r in rows)
    out: dict = {"observations": n, "covered": hits}
    if not n:
        out["verdict"] = "no observations yet"
        return out
    target = sum(r["coverage"] for r in rows) / n
    low, high = wilson_interval(hits, n)
    out.update({
        "observed_coverage": round(hits / n, 3),
        "promised_coverage": round(target, 3),
        "interval_95": [round(low, 3), round(high, 3)],
    })
    if n < MIN_OBSERVATIONS:
        out["verdict"] = f"too few observations (need {MIN_OBSERVATIONS})"
    elif high < target:
        out["verdict"] = "below target — run `molecule calibrate --from-feedback`"
    else:
        out["verdict"] = "holding"
    by_category: dict[str, list[int]] = {}
    for r in rows:
        by_category.setdefault(r["category"], []).append(r["covered"])
    out["by_category"] = {
        name: {"observations": len(v), "observed_coverage": round(sum(v) / len(v), 3)}
        for name, v in by_category.items()
    }
    return out
