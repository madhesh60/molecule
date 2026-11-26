"""conformal.py — a coverage promise for `mol_context`, by Mondrian conformal prediction.

The question an agent cares about is not "what is the best section?" but
"is the answer in what you gave me?". 0.2 answered with a hand-tuned rule
(keep every chunk scoring ≥ 60% of the best). 0.3 answers with a number it
can back up:

    For a question the docs answer, the context contains the answering
    section with probability ≥ 1 − α (default 90%).

How — split conformal prediction (Vovk et al. 2005; Angelopoulos & Bates 2021):

  1. **Conformity score.** For a question q and candidate chunk c,
     r(q, c) = score(q, c) / max_c' score(q, c'): the ranker's score relative
     to the leader. The leader always scores 1.0, so a set is never empty.
  2. **Calibrate.** On n labeled questions, record r(q, gold chunk) — 0 when
     the gold chunk is not among the `POOL_SIZE` candidates at all.
  3. **The bar.** τ = the ⌊α(n + 1)⌋-th smallest of those n scores.
  4. **The set.** At query time, every candidate with r ≥ τ.

If the calibration questions and a new one are exchangeable, the gold chunk
is in the set with probability ≥ 1 − α — distribution-free, whatever the
ranker's mistakes. The set adapts: a clear winner gets one chunk, an
ambiguous question several.

**Why Mondrian.** Exchangeability fails across documents in one predictable
way: their mix of easy and hard questions differs. Calibrated on two
documents and tested on a third, a single bar held 90% on two and fell to
84.6% on the one with more reworded questions (docs/STUDIES.md, STUDY-05).
Mondrian conformal prediction (Vovk et al. 2003) calibrates each *category*
of question separately, so the guarantee holds within each category and a
different mix no longer breaks it. The category here is the relevance label
Molecule already computes for the leading chunk — `high` or `medium` — so
no new threshold is introduced. With it, 90% held on all three held-out
documents. Questions whose leader is `low` get no promise at all: Molecule
says it is guessing instead.

The guarantee is about questions like the calibration ones. Molecule ships
a calibration fitted on its development documents; STUDY-05 reports how it
transfers to a document written after it was frozen. A store can be
re-calibrated on its own labeled questions (`molecule calibrate FILE`) or on
the agent's own `useful` votes (`molecule calibrate --from-feedback`) — the
honest way to make the promise about *your* docs — and `promise_audit`
measures whether it holds in real use.

A calibration is keyed by the embedding model and every ranking setting that
shapes the score. Change one, and the calibration no longer applies: the
compiler falls back to the 0.2 rule and says so, never a silently wrong promise.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from dataclasses import dataclass, field
from importlib import resources
from typing import TYPE_CHECKING

import numpy as np

from molecule.db import utc_now_iso

if TYPE_CHECKING:
    from molecule.config import MoleculeConfig
    from molecule.core.retriever import ChunkScores

POOL_SIZE = 12          # candidates considered for a set (the compiler's pool)
MIN_CALIBRATION = 20    # fewer labeled questions than this cannot support a promise
BINS = ("high", "medium")
SCORING_VERSION = 1     # bump when the conformity score itself changes meaning
_SHIPPED = "calibration.json"
_WS = re.compile(r"\s+")


def _quantile_bar(sorted_scores: tuple[float, ...], coverage: float) -> float | None:
    """τ for coverage 1 − α: the ⌊α(n + 1)⌋-th smallest score, or None when
    n is too small to support that coverage."""
    alpha = 1.0 - coverage
    # Rounded first: 1 − 0.9 is 0.0999…, which would floor one rank too low.
    rank = math.floor(round(alpha * (len(sorted_scores) + 1), 9))
    if rank < 1:
        return None
    return float(sorted_scores[rank - 1])


@dataclass(frozen=True)
class Calibration:
    """Sorted conformity scores of the gold chunk, per question category."""

    key: str                                   # embedder + ranking-settings signature
    bins: dict[str, tuple[float, ...]] = field(default_factory=dict)
    source: str = "labeled"                    # shipped | labeled | feedback
    created_at: str = ""

    @property
    def n(self) -> int:
        return sum(len(scores) for scores in self.bins.values())

    def bar(self, coverage: float, category: str) -> tuple[float | None, str]:
        """(τ, the category it was computed for). A category with too few
        questions for this coverage falls back to all questions pooled —
        still a valid (marginal) conformal bar."""
        own = _quantile_bar(self.bins.get(category, ()), coverage)
        if own is not None:
            return own, category
        pooled = tuple(sorted(s for scores in self.bins.values() for s in scores))
        return _quantile_bar(pooled, coverage), "pooled"

    def public(self) -> dict:
        return {
            "source": self.source,
            "calibration_questions": self.n,
            "per_category": {name: len(scores) for name, scores in self.bins.items()},
        }


def calibration_key(config: MoleculeConfig) -> str:
    """Identity of everything that shapes the conformity score."""
    from molecule.core.chunker import CHUNKER_VERSION
    from molecule.core.embed_text import EMBEDDING_TEXT_VERSION
    from molecule.core.embedder import embedder_name

    settings = (
        SCORING_VERSION, CHUNKER_VERSION, EMBEDDING_TEXT_VERSION,
        config.emb_weight, config.keyword_weight, config.heading_boost,
        config.query_expansion, config.passage_vectors, config.passage_weight,
        config.chunk_embed_tokens, config.max_chunk_tokens, config.min_chunk_tokens,
        config.heading_split_depth, config.relevance_high, config.relevance_low,
    )
    digest = hashlib.sha1(repr(settings).encode()).hexdigest()[:10]
    return f"{embedder_name(config)}|{digest}"


def conformity(scores: ChunkScores, rows: list[int] | np.ndarray) -> np.ndarray:
    """r(q, c) for the given candidate rows: score relative to the leader."""
    final = scores.final[np.asarray(rows, dtype=np.int64)].astype(np.float64)
    top = float(scores.final.max()) if len(scores.final) else 0.0
    return final / top if top > 0 else np.zeros_like(final)


def gold_conformity(scores: ChunkScores, gold_rows: set[int]) -> float:
    """r(q, gold) for one labeled question; 0 if no gold chunk is a candidate."""
    pool = [int(r) for r in scores.order()[:POOL_SIZE]]
    hits = [r for r in pool if r in gold_rows]
    if not hits:
        return 0.0
    return float(conformity(scores, hits).max())


def category(scores: ChunkScores, config: MoleculeConfig) -> str:
    """The Mondrian category of a question: its leader's relevance label."""
    from molecule.core.retriever import chunk_relevance

    if not len(scores.final):
        return "low"
    return chunk_relevance(scores, int(scores.order()[0]), config)


# --- persistence -------------------------------------------------------------------------

def save(conn: sqlite3.Connection, calibration: Calibration) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO calibration (key, gold_scores, source, created_at) "
        "VALUES (?,?,?,?)",
        (calibration.key, json.dumps({k: list(v) for k, v in calibration.bins.items()}),
         calibration.source, calibration.created_at or utc_now_iso()),
    )
    conn.commit()


def _bins(raw: dict | list) -> dict[str, tuple[float, ...]]:
    if isinstance(raw, list):                       # a single, unbinned calibration
        raw = {"pooled": raw}
    return {name: tuple(sorted(float(s) for s in scores)) for name, scores in raw.items()}


def _from_store(conn: sqlite3.Connection, key: str) -> Calibration | None:
    try:
        row = conn.execute(
            "SELECT key, gold_scores, source, created_at FROM calibration WHERE key=?", (key,)
        ).fetchone()
    except sqlite3.OperationalError:
        return None
    if row is None:
        return None
    return Calibration(row["key"], _bins(json.loads(row["gold_scores"])), row["source"],
                       row["created_at"])


def shipped_calibrations() -> dict[str, dict[str, list[float]]]:
    """The calibrations that ship with the package, by key."""
    try:
        text = resources.files("molecule").joinpath(_SHIPPED).read_text(encoding="utf-8")
    except (FileNotFoundError, OSError):
        return {}
    return json.loads(text).get("calibrations", {})


def active_calibration(conn: sqlite3.Connection, config: MoleculeConfig) -> Calibration | None:
    """The store's own calibration if it has one, else the shipped one, else None."""
    key = calibration_key(config)
    own = _from_store(conn, key)
    if own is not None:
        return own
    shipped = shipped_calibrations().get(key)
    if shipped:
        return Calibration(key, _bins(shipped), "shipped")
    return None


def make_calibration(
    gold: dict[str, list[float]] | list[float], key: str, source: str
) -> Calibration:
    return Calibration(key, _bins(gold), source, utc_now_iso())


# --- fitting -------------------------------------------------------------------------------

def _gold_rows(scores: ChunkScores, query: dict, bodies: dict[str, str]) -> set[int]:
    """Rows a labeled question counts as answered by (eval.py's label formats)."""
    from molecule.core.eval import _matches

    ids = scores.corpus.ids
    if "answer" in query:
        needle = _WS.sub(" ", query["answer"])
        return {i for i, cid in enumerate(ids) if needle in bodies.get(cid, "")}
    expected = query["expected_chunk_id"]
    wanted = [expected] if isinstance(expected, str) else list(expected)
    return {i for i, cid in enumerate(ids) if any(_matches(cid, e) for e in wanted)}


def collect_gold(
    conn: sqlite3.Connection, config: MoleculeConfig,
    pairs: list[tuple[str, set[int] | dict]],
) -> tuple[dict[str, list[float]], dict[str, int]]:
    """Per-category gold conformity scores for labeled (question, label) pairs.

    Questions are scored without feedback — a vote must not vouch for its
    own question. Returns (scores per category, counts of what was skipped)."""
    from molecule.core.retriever import score_chunks

    bodies = {
        r["chunk_id"]: _WS.sub(" ", r["content"])
        for r in conn.execute("SELECT chunk_id, content FROM chunks")
    } if any(isinstance(label, dict) for _, label in pairs) else {}
    gold: dict[str, list[float]] = {name: [] for name in BINS}
    skipped = {"no_matching_chunk": 0, "flagged_low": 0}
    for query, label in pairs:
        scores = score_chunks(query, conn, config, use_feedback=False)
        rows = label if isinstance(label, set) else _gold_rows(scores, label, bodies)
        if not rows:
            skipped["no_matching_chunk"] += 1
            continue
        group = category(scores, config)
        if group not in gold:          # "low": Molecule would say it is guessing
            skipped["flagged_low"] += 1
            continue
        gold[group].append(gold_conformity(scores, rows))
    return gold, skipped


def _fit(conn: sqlite3.Connection, config: MoleculeConfig,
         pairs: list[tuple[str, set[int] | dict]], source: str) -> dict:
    gold, skipped = collect_gold(conn, config, pairs)
    usable = sum(len(scores) for scores in gold.values())
    if usable < MIN_CALIBRATION:
        return {"error": f"need at least {MIN_CALIBRATION} usable labeled questions, got "
                         f"{usable} (skipped: {skipped})"}
    calibration = make_calibration(gold, calibration_key(config), source)
    save(conn, calibration)
    return {
        "key": calibration.key,
        "source": source,
        **calibration.public(),
        "skipped": skipped,
        "bars_at_90": {name: calibration.bar(0.9, name)[0] for name in BINS},
    }


def calibrate_from_queries(
    conn: sqlite3.Connection, config: MoleculeConfig, queries: list
) -> dict:
    """Fit the store's calibration on labeled questions (the eval formats:
    `expected_chunk_id` or `answer`). Unlabeled questions are ignored."""
    pairs: list[tuple[str, set[int] | dict]] = [
        (q["query"], q) for q in queries
        if isinstance(q, dict) and q.get("query") and ("answer" in q or "expected_chunk_id" in q)
    ]
    return _fit(conn, config, pairs, "labeled")


def calibrate_from_feedback(conn: sqlite3.Connection, config: MoleculeConfig) -> dict:
    """Fit the store's calibration on the agent's own `useful` votes: each
    (question, chunk that helped) is a labeled example from real use."""
    from molecule.core.retriever import chunk_corpus

    rows = conn.execute(
        "SELECT f.query, f.chunk_id FROM chunk_feedback f JOIN chunks c "
        "ON c.chunk_id = f.chunk_id WHERE f.useful = 1 AND f.query IS NOT NULL "
        "AND trim(f.query) != '' ORDER BY f.id"
    ).fetchall()
    by_query: dict[str, set[str]] = {}
    for row in rows:
        by_query.setdefault(row["query"].strip(), set()).add(row["chunk_id"])
    row_of = chunk_corpus(conn, config).row_of
    pairs: list[tuple[str, set[int] | dict]] = [
        (q, {row_of[c] for c in ids if c in row_of}) for q, ids in by_query.items()
    ]
    return _fit(conn, config, pairs, "feedback")
