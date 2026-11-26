"""check_labels.py — validate every labeled query set against its document.

    python benchmarks/check_labels.py

A query is labeled with an *answer phrase*. The benchmark counts a hit when
the returned text contains that phrase, so the label is only fair if the
phrase occurs in exactly one chunk of the document (and, when the query names
its section, in that section). This script checks exactly that, using only the
chunker — it never ranks anything, so running it cannot leak blind results.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from molecule.config import MoleculeConfig  # noqa: E402
from molecule.core.chunker import chunk_text  # noqa: E402
from molecule.core.markdown import inline_headings  # noqa: E402

BENCH = ROOT / "benchmarks"
_WS = re.compile(r"\s+")

# query file -> the document its answer phrases must come from
LABELED_SETS: dict[str, Path] = {
    "handbook_direct": BENCH / "corpus" / "handbook.md",
    "handbook_paraphrase": BENCH / "corpus" / "handbook.md",
    "handbook_reworded": BENCH / "corpus" / "handbook.md",
    "handbook_multihop": BENCH / "corpus" / "handbook.md",
    "blind_direct": BENCH / "corpus" / "blind_firmware.md",
    "blind_paraphrase": BENCH / "corpus" / "blind_firmware.md",
    "blind2_direct": BENCH / "corpus" / "blind_dataplatform.md",
    "blind2_paraphrase": BENCH / "corpus" / "blind_dataplatform.md",
    "blind2_multihop": BENCH / "corpus" / "blind_dataplatform.md",
}


def _norm(text: str) -> str:
    return _WS.sub(" ", text)


def check(name: str, document: Path) -> list[str]:
    """Problems with one query file (empty when every label is sound)."""
    config = MoleculeConfig(embedding_model="hashing")
    chunks = chunk_text(document.read_text(encoding="utf-8"), config)
    # A section merged into a neighbour keeps its heading inside the body.
    bodies = [([*c.heading_path, *inline_headings(c.content)], _norm(c.content))
              for c in chunks]
    queries = json.loads((BENCH / "queries" / f"{name}.json").read_text(encoding="utf-8"))
    problems: list[str] = []
    for q in queries:
        for answer in q.get("answers") or [q["answer"]]:
            where = [path for path, body in bodies if _norm(answer) in body]
            if len(where) != 1:
                found = [" › ".join(p) for p in where] or ["nowhere"]
                problems.append(f"{name}: {answer!r} occurs in {len(where)} chunks: {found}")
            elif q.get("section") and not any(q["section"] in h for h in where[0]):
                problems.append(
                    f"{name}: {answer!r} is in {' › '.join(where[0])}, not {q['section']!r}"
                )
    return problems


def main() -> int:
    problems = [p for name, doc in LABELED_SETS.items() for p in check(name, doc)]
    for problem in problems:
        print(problem)
    print(f"{len(LABELED_SETS)} query sets checked, {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
