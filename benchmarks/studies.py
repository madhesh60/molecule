"""studies.py — the experiments behind Molecule 0.3's design decisions.

    python benchmarks/studies.py collect     # one pass: candidates + cross-encoder logits
    python benchmarks/studies.py analyse     # every study, from the cache
    python benchmarks/studies.py ship        # fit src/molecule/calibration.json

`collect` ingests each *development* document into a fresh store, runs the
first-stage ranker for every labeled development question, keeps the top
candidates with their gold labels and scores them with several cross-encoder
variants. `analyse` then answers each design question offline from that cache
and writes `benchmarks/results/studies.json`, which docs/STUDIES.md quotes.

Development data only: AGENTS.md (frozen snapshot), the handbook and the
firmware notes (the 0.2 blind set, now used for development). The 0.3 blind
set — the data-platform runbook — is never touched here; it is scored once,
by run_benchmarks.py, after every setting below was frozen.

Protocol for every choice: pick on the pooled development questions, and
check the choice also holds leaving each document out in turn.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "benchmarks"
sys.path.insert(0, str(ROOT / "src"))

from molecule import Molecule, MoleculeConfig  # noqa: E402
from molecule.core.retriever import relevance_evidence, score_chunks  # noqa: E402

CACHE = BENCH / "results" / "study_cache.json"
OUT = BENCH / "results" / "studies.json"
POOL = 20
_WS = re.compile(r"\s+")

AGENTS = BENCH / "corpus" / "agents" / "AGENTS.md"
HANDBOOK = BENCH / "corpus" / "handbook.md"
FIRMWARE = BENCH / "corpus" / "blind_firmware.md"

# document -> {set name: (query file, kind)}; kind: in (answerable) | oos (off-topic)
DEV: dict[str, tuple[Path, dict[str, tuple[str, str]]]] = {
    "agents": (AGENTS, {
        "agents_direct": ("eval_queries", "in"),
        "agents_paraphrase": ("eval_queries_adversarial", "in"),
        "agents_oos": ("oos_dev", "oos"),
    }),
    "handbook": (HANDBOOK, {
        "handbook_direct": ("handbook_direct", "in"),
        "handbook_paraphrase": ("handbook_paraphrase", "in"),
        "handbook_reworded": ("handbook_reworded", "in"),
        "handbook_oos": ("handbook_oos", "oos"),
    }),
    "firmware": (FIRMWARE, {
        "firmware_direct": ("blind_direct", "in"),
        "firmware_paraphrase": ("blind_paraphrase", "in"),
        "firmware_oos": ("blind_oos", "oos"),
    }),
}

# name -> (model, onnx file, max tokens, how many candidates it re-reads)
RERANKERS: dict[str, tuple[str, str, int, int]] = {
    "L6": ("cross-encoder/ms-marco-MiniLM-L6-v2", "onnx/model.onnx", 320, POOL),
    "L6-q8": ("cross-encoder/ms-marco-MiniLM-L6-v2", "onnx/model_quint8_avx2.onnx", 320, 10),
    "L4": ("cross-encoder/ms-marco-MiniLM-L4-v2", "onnx/model.onnx", 320, 10),
    "L2": ("cross-encoder/ms-marco-MiniLM-L2-v2", "onnx/model.onnx", 320, 10),
}


def _norm(text: str) -> str:
    return _WS.sub(" ", text)


# --- A cross-encoder, for STUDY-02/04 only ---------------------------------------------
# The precision stage did not earn a place in the product (STUDY-02), so its
# loader lives here, where the experiment that rejected it can be re-run.

class CrossEncoder:
    """A BERT-style cross-encoder (one relevance logit per pair) on ONNX Runtime."""

    def __init__(self, model_name: str, onnx_file: str) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        from molecule.core.embedder import _hf_file

        self.tokenizer = Tokenizer.from_file(_hf_file(model_name, "tokenizer.json"))
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("[PAD]") or 0,
                                      pad_token="[PAD]")
        options = ort.SessionOptions()
        options.log_severity_level = 3
        self.session = ort.InferenceSession(_hf_file(model_name, onnx_file), options,
                                            providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.session.get_inputs()}

    def score(self, query: str, passages: list[str], max_tokens: int) -> np.ndarray:
        if not passages:
            return np.zeros(0, dtype=np.float32)
        self.tokenizer.enable_truncation(max_length=max_tokens, strategy="only_second")
        out = np.zeros(len(passages), dtype=np.float32)
        for start in range(0, len(passages), 8):
            batch = self.tokenizer.encode_batch([(query, p) for p in passages[start:start + 8]])
            feed = {"input_ids": np.array([e.ids for e in batch], dtype=np.int64),
                    "attention_mask": np.array([e.attention_mask for e in batch], dtype=np.int64)}
            if "token_type_ids" in self.inputs:
                feed["token_type_ids"] = np.array([e.type_ids for e in batch], dtype=np.int64)
            logits = self.session.run(None, feed)[0]
            out[start:start + len(batch)] = logits.reshape(len(batch), -1)[:, 0]
        return out


def probability(logits: np.ndarray) -> np.ndarray:
    """Logit → P(relevant)."""
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(logits, dtype=np.float64), -40, 40)))


def passage_text(heading_path: list[str], content: str) -> str:
    """What the cross-encoder reads for a section: its title, then its body."""
    title = " › ".join(heading_path[1:] or heading_path)
    return title + "\n" + content


def _load(name: str) -> list[dict]:
    path = BENCH / "queries" / f"{name}.json"
    if not path.exists():
        path = ROOT / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _is_gold(query: dict, chunk_id: str, content: str) -> bool:
    if "answer" in query:
        return _norm(query["answer"]) in _norm(content)
    expected = query.get("expected_chunk_id")
    return bool(expected) and (chunk_id == expected or chunk_id.startswith(expected + " §"))


# --- collect ----------------------------------------------------------------------------

def collect() -> None:
    rerankers = {name: CrossEncoder(model, onnx) for name, (model, onnx, _, _) in
                 RERANKERS.items()}
    timing: dict[str, float] = {}
    out: dict = {"pool": POOL, "rerankers": {k: list(v) for k, v in RERANKERS.items()},
                 "docs": {}}
    for doc_name, (doc, sets) in DEV.items():
        tmp = Path(tempfile.mkdtemp(prefix="molecule_study_"))
        cfg = MoleculeConfig(db_path=tmp / ".molecule" / "store.db", auto_sync=False,
                             rerank="off")
        try:
            with Molecule(config=cfg) as mol:
                ingest = mol.ingest(doc)
                rows = {r["chunk_id"]: r for r in mol._conn.execute(
                    "SELECT chunk_id, heading_path, content, token_count FROM chunks")}
                doc_out: dict = {"chunks": ingest["total"], "sets": {}}
                for set_name, (query_file, kind) in sets.items():
                    records = []
                    for query in _load(query_file):
                        scores = score_chunks(query["query"], mol._conn, cfg)
                        order = [int(r) for r in scores.order()[:POOL]]
                        ids = [scores.corpus.ids[r] for r in order]
                        passages = [passage_text(json.loads(rows[i]["heading_path"]),
                                                 rows[i]["content"]) for i in ids]
                        record = {
                            "query": query["query"],
                            "ids": ids,
                            "gold": [_is_gold(query, i, rows[i]["content"]) for i in ids]
                            if kind == "in" else [False] * len(ids),
                            "gold_anywhere": kind == "in" and any(
                                _is_gold(query, cid, r["content"]) for cid, r in rows.items()),
                            "final": [float(scores.final[r]) for r in order],
                            "base": [float(scores.final[r] / scores.learned[r]) for r in order],
                            "dense": [float(scores.dense[r]) for r in order],
                            "keyword": [float(scores.keyword[r]) for r in order],
                            "tokens": [int(rows[i]["token_count"]) for i in ids],
                            "ce": {},
                        }
                        for name, reranker in rerankers.items():
                            _, _, max_tokens, depth = RERANKERS[name]
                            start = time.perf_counter()
                            logits = reranker.score(query["query"], passages[:depth], max_tokens)
                            timing[name] = timing.get(name, 0.0) + time.perf_counter() - start
                            record["ce"][name] = [round(float(x), 4) for x in logits]
                        records.append(record)
                    doc_out["sets"][set_name] = {"kind": kind, "queries": records}
                    print(f"[collect] {set_name}: {len(records)} questions", flush=True)
                out["docs"][doc_name] = doc_out
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    n_queries = sum(len(s["queries"]) for d in out["docs"].values() for s in d["sets"].values())
    out["ms_per_query"] = {name: round(1000 * t / n_queries, 1) for name, t in timing.items()}
    CACHE.write_text(json.dumps(out) + "\n", encoding="utf-8")
    print(f"wrote {CACHE} ({n_queries} questions); ms per question: {out['ms_per_query']}")


# --- shared helpers for the analyses -------------------------------------------------------

def _records(cache: dict, kind: str = "in", docs: set[str] | None = None):
    for doc_name, doc in cache["docs"].items():
        if docs is not None and doc_name not in docs:
            continue
        for set_name, block in doc["sets"].items():
            if block["kind"] == kind:
                for record in block["queries"]:
                    yield doc_name, set_name, record


def _rank_of_gold(order: list[int], gold: list[bool]) -> int | None:
    for rank, row in enumerate(order, start=1):
        if gold[row]:
            return rank
    return None


def _metrics(ranks: list[int | None]) -> dict:
    n = len(ranks)
    return {
        "n": n,
        "hit_at_1": round(sum(r == 1 for r in ranks) / n, 4),
        "hit_at_3": round(sum(bool(r) and r <= 3 for r in ranks) / n, 4),
        "mrr": round(sum(1 / r for r in ranks if r) / n, 4),
    }


def combined_scores(record: dict, variant: str, depth: int, weight: float) -> np.ndarray:
    """The 0.3 combination, as shipped in retriever.py: within the re-read
    depth, final = (w·p + (1 − w)·base/base_top) × learned; below it the
    cross-encoder term counts as 0."""
    base = np.asarray(record["base"], dtype=np.float64)
    learned = np.asarray(record["final"], dtype=np.float64) / np.where(base > 0, base, 1.0)
    top = base.max() if len(base) and base.max() > 0 else 1.0
    relative = base / top
    p = np.zeros(len(base))
    logits = record["ce"][variant][:depth]
    p[: len(logits)] = probability(np.asarray(logits))
    return (weight * p + (1.0 - weight) * relative) * learned


def _order(scores: np.ndarray) -> list[int]:
    return [int(i) for i in np.argsort(-scores, kind="stable")]


# --- STUDY-02: does a cross-encoder re-read help, and in which form? ----------------------------

def study_rerank(cache: dict) -> dict:
    out: dict = {"first_stage": {}, "variants": {}}
    sets: dict[str, list[dict]] = {}
    for _, set_name, record in _records(cache):
        sets.setdefault(set_name, []).append(record)
    pooled = [r for records in sets.values() for r in records]

    def evaluate(rank_fn) -> dict:
        per_set = {name: _metrics([rank_fn(r) for r in records])
                   for name, records in sets.items()}
        return {"pooled": _metrics([rank_fn(r) for r in pooled]), "per_set": per_set}

    out["first_stage"] = evaluate(lambda r: _rank_of_gold(list(range(len(r["ids"]))), r["gold"]))
    for variant, (_, _, _, max_depth) in cache["rerankers"].items():
        for depth in (5, 10, 20):
            if depth > max_depth:
                continue
            for weight in (0.3, 0.5, 0.7, 0.85, 1.0):
                key = f"{variant} top-{depth} w={weight}"
                out["variants"][key] = evaluate(
                    lambda r, v=variant, d=depth, w=weight: _rank_of_gold(
                        _order(combined_scores(r, v, d, w)), r["gold"]))
    out["ms_per_question"] = cache["ms_per_query"]
    return out


# --- STUDY-03: adaptive compute — rerank only when the first stage is unsure -------------------

def _first_stage_margin(record: dict) -> tuple[float, float]:
    final = record["final"]
    first, second = final[0], (final[1] if len(final) > 1 else 0.0)
    margin = (first - second) / first if first > 0 else 0.0
    evidence = relevance_evidence(record["dense"][0], record["keyword"][0])
    return margin, evidence


def study_gate(cache: dict, variant: str, depth: int, weight: float) -> dict:
    pooled = [r for _, _, r in _records(cache)]
    paraphrased = [r for _, s, r in _records(cache) if "direct" not in s]
    direct = [r for _, s, r in _records(cache) if "direct" in s]
    rows = []
    for margin_bar in (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.01):
        for evidence_bar in (0.0, 0.5, 0.6, 0.7, 0.8):
            def rank(record: dict) -> tuple[int | None, bool]:
                margin, evidence = _first_stage_margin(record)
                reread = margin < margin_bar or evidence < evidence_bar
                order = (_order(combined_scores(record, variant, depth, weight)) if reread
                         else list(range(len(record["ids"]))))
                return _rank_of_gold(order, record["gold"]), reread

            pooled_runs = [rank(r) for r in pooled]
            rows.append({
                "margin_bar": margin_bar, "evidence_bar": evidence_bar,
                "reread_share": round(sum(x[1] for x in pooled_runs) / len(pooled), 3),
                "reread_share_direct": round(sum(rank(r)[1] for r in direct) / len(direct), 3),
                "pooled": _metrics([x[0] for x in pooled_runs]),
                "paraphrased": _metrics([rank(r)[0] for r in paraphrased]),
                "direct": _metrics([rank(r)[0] for r in direct]),
            })
    return {"variant": variant, "depth": depth, "weight": weight, "grid": rows}


# --- STUDY-04: saying "the docs do not cover this" -------------------------------------------

def _evidence_kinds(record: dict, variant: str, depth: int) -> dict[str, float]:
    p = probability(np.asarray(record["ce"][variant][:depth]))
    return {
        "first_stage": relevance_evidence(record["dense"][0], record["keyword"][0]),
        "cross_encoder": float(p.max()) if len(p) else 0.0,
    }


def _threshold_for(values: list[float], max_false_refusals: float) -> float:
    """Largest bar that refuses at most `max_false_refusals` of answerable questions."""
    ordered = sorted(values)
    allowed = int(math.floor(max_false_refusals * len(ordered)))
    return ordered[allowed] if allowed < len(ordered) else ordered[-1]


def study_abstention(cache: dict, variant: str, depth: int) -> dict:
    out: dict = {}
    docs = list(cache["docs"])
    for kind in ("first_stage", "cross_encoder"):
        rows = {}
        for held_out in docs:
            fit_docs = set(docs) - {held_out}
            answerable = [_evidence_kinds(r, variant, depth)[kind]
                          for _, _, r in _records(cache, "in", fit_docs)]
            bar = _threshold_for(answerable, 0.05)
            test_in = [_evidence_kinds(r, variant, depth)[kind]
                       for _, _, r in _records(cache, "in", {held_out})]
            test_oos = [_evidence_kinds(r, variant, depth)[kind]
                        for _, _, r in _records(cache, "oos", {held_out})]
            rows[held_out] = {
                "bar": round(bar, 4),
                "answerable_kept": f"{sum(v >= bar for v in test_in)}/{len(test_in)}",
                "off_topic_refused": f"{sum(v < bar for v in test_oos)}/{len(test_oos)}",
            }
        all_in = [_evidence_kinds(r, variant, depth)[kind] for _, _, r in _records(cache, "in")]
        all_oos = [_evidence_kinds(r, variant, depth)[kind] for _, _, r in _records(cache, "oos")]
        bar = _threshold_for(all_in, 0.05)
        out[kind] = {
            "leave_one_document_out": rows,
            "pooled_bar": round(bar, 4),
            "pooled_answerable_kept": f"{sum(v >= bar for v in all_in)}/{len(all_in)}",
            "pooled_off_topic_refused": f"{sum(v < bar for v in all_oos)}/{len(all_oos)}",
            "auc": round(_auc(all_in, all_oos), 4),
        }
    return out


def _auc(positives: list[float], negatives: list[float]) -> float:
    """P(score of a random answerable question > score of a random off-topic one)."""
    wins = sum((p > n) + 0.5 * (p == n) for p in positives for n in negatives)
    return wins / (len(positives) * len(negatives))


# --- STUDY-05: a coverage promise for mol_context (split conformal) -----------------------

def _conformity(record: dict, kind: str, variant: str, depth: int, weight: float) -> np.ndarray:
    """Per-candidate score the context set is built from; larger = more likely gold."""
    if kind == "ratio":                       # 0.2's gate: score relative to the leader
        final = np.asarray(record["final"][:depth], dtype=np.float64)
        return final / final.max() if final.max() > 0 else final
    combined = combined_scores(record, variant, depth, weight)[:depth]
    if kind == "combined_ratio":
        return combined / combined.max() if combined.max() > 0 else combined
    if kind == "probability":                 # absolute P(answers the question)
        return probability(np.asarray(record["ce"][variant][:depth])).astype(np.float64)
    raise ValueError(kind)


def conformal_threshold(gold_scores: list[float], alpha: float) -> float:
    """Split-conformal bar: include every candidate scoring at least this, and
    (for exchangeable questions) the gold one is included with prob ≥ 1 − alpha.
    A question whose gold candidate was not in the pool scores −inf."""
    n = len(gold_scores)
    rank = math.floor(round(alpha * (n + 1), 9))   # the rank-th smallest gold score
    if rank < 1:
        return -math.inf
    return sorted(gold_scores)[rank - 1]


def _gold_score(record: dict, scores: np.ndarray) -> float:
    gold = [s for s, g in zip(scores, record["gold"][: len(scores)]) if g]
    return float(max(gold)) if gold else -math.inf


def study_conformal(cache: dict, variant: str, depth: int, weight: float) -> dict:
    docs = list(cache["docs"])
    out: dict = {}
    for kind in ("ratio", "combined_ratio", "probability"):
        per_alpha: dict = {}
        for alpha in (0.05, 0.1, 0.2):
            folds = {}
            for held_out in docs:
                fit = [_gold_score(r, _conformity(r, kind, variant, depth, weight))
                       for _, _, r in _records(cache, "in", set(docs) - {held_out})]
                bar = conformal_threshold(fit, alpha)
                covered, sizes, tokens = 0, [], []
                for _, _, r in _records(cache, "in", {held_out}):
                    scores = _conformity(r, kind, variant, depth, weight)
                    chosen = [i for i, s in enumerate(scores) if s >= bar]
                    covered += any(r["gold"][i] for i in chosen)
                    sizes.append(len(chosen))
                    tokens.append(sum(r["tokens"][i] for i in chosen))
                n = len(sizes)
                folds[held_out] = {
                    "bar": round(bar, 4) if math.isfinite(bar) else None,
                    "coverage": round(covered / n, 3),
                    "mean_set_size": round(statistics.mean(sizes), 2),
                    "mean_set_tokens": round(statistics.mean(tokens)),
                }
            per_alpha[str(alpha)] = {
                "folds": folds,
                "min_coverage": min(f["coverage"] for f in folds.values()),
                "mean_set_size": round(statistics.mean(f["mean_set_size"]
                                                       for f in folds.values()), 2),
                "mean_set_tokens": round(statistics.mean(f["mean_set_tokens"]
                                                         for f in folds.values())),
            }
        out[kind] = per_alpha
    return out


def analyse() -> None:
    cache = json.loads(CACHE.read_text(encoding="utf-8"))
    results: dict = {"rerank": study_rerank(cache)}
    choice = ("L6", 10, 0.7)
    results["gate"] = study_gate(cache, *choice)
    results["abstention"] = study_abstention(cache, choice[0], choice[1])
    results["conformal"] = study_conformal(cache, *choice)
    OUT.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


SHIPPED = ROOT / "src" / "molecule" / "calibration.json"
SHIPPED_EMBEDDERS = ("all-MiniLM-L6-v2", "hashing")


def _labeled(query_file: str) -> list[dict]:
    return [q for q in _load(query_file) if "answer" in q or "expected_chunk_id" in q]


def ship() -> None:
    """Fit the calibration that ships with the package: every answerable
    development question, through the real pipeline (default settings), for
    the default model and for the zero-download hashing embedder."""
    from molecule.core.conformal import calibration_key, collect_gold

    calibrations: dict = {}
    counts: dict = {}
    for model in SHIPPED_EMBEDDERS:
        gold: dict[str, list[float]] = {}
        key = ""
        for doc_name, (doc, sets) in DEV.items():
            tmp = Path(tempfile.mkdtemp(prefix="molecule_ship_"))
            cfg = MoleculeConfig(db_path=tmp / ".molecule" / "store.db", auto_sync=False,
                                 embedding_model=model)
            try:
                with Molecule(config=cfg) as mol:
                    mol.ingest(doc)
                    pairs = [(q["query"], q) for query_file, kind in sets.values()
                             if kind == "in" for q in _labeled(query_file)]
                    found, skipped = collect_gold(mol._conn, cfg, pairs)
                    key = calibration_key(cfg)
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
            for name, scores in found.items():
                gold.setdefault(name, []).extend(round(s, 6) for s in scores)
            counts.setdefault(model, {})[doc_name] = {
                **{name: len(scores) for name, scores in found.items()}, **skipped}
        calibrations[key] = {name: sorted(scores) for name, scores in gold.items()}
    SHIPPED.write_text(json.dumps({
        "version": 1,
        "about": "Mondrian conformal calibration for mol_context's coverage promise. "
                 "Fitted by `python benchmarks/studies.py ship` on every answerable "
                 "development question (AGENTS.md snapshot, handbook, firmware notes); "
                 "see docs/STUDIES.md, STUDY-05.",
        "questions": counts,
        "calibrations": calibrations,
    }, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {SHIPPED}: {json.dumps(counts)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Molecule 0.3 design studies.")
    parser.add_argument("step", choices=["collect", "analyse", "ship"])
    args = parser.parse_args()
    {"collect": collect, "analyse": analyse, "ship": ship}[args.step]()


if __name__ == "__main__":
    main()
