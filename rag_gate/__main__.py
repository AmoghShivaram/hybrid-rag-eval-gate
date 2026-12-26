"""Command line: python -m rag_gate examples/dataset.json --baseline examples/baseline.json"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rag_gate.evaluator import Question, evaluate, gate
from rag_gate.search import HybridSearch


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag_gate", description=__doc__)
    parser.add_argument("dataset", help='JSON: {"documents": {id: text}, "questions": [...]}')
    parser.add_argument("--mode", choices=HybridSearch.MODES, default="hybrid")
    parser.add_argument("-k", type=int, default=3)
    parser.add_argument("--min-recall", type=float, default=0.8)
    parser.add_argument("--min-mrr", type=float, default=0.7)
    parser.add_argument("--max-drop", type=float, default=0.02, help="allowed fall from the baseline")
    parser.add_argument("--baseline", help="scores from an earlier run")
    parser.add_argument("--save", help="write the scores here, to use as the next baseline")
    args = parser.parse_args(argv)
    try:
        data = json.loads(Path(args.dataset).read_text(encoding="utf-8-sig"))
        questions = [Question(q["question"], frozenset(q["relevant"])) for q in data["questions"]]
        unknown = set().union(*(q.relevant for q in questions)) - data["documents"].keys()
        if unknown:
            raise ValueError(f"questions point to unknown documents: {', '.join(sorted(unknown))}")
        baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8")) if args.baseline else None
        scores = evaluate(HybridSearch(data["documents"], args.mode).search, questions, args.k)
        if args.save:
            Path(args.save).write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        print(f"cannot run: {error!r}", file=sys.stderr)
        return 2

    print(f"{args.mode}, {len(questions)} questions, top {args.k}: "
          + ", ".join(f"{name} {value:.2f}" for name, value in scores.items()))
    problems = gate(scores, {"recall": args.min_recall, "mrr": args.min_mrr}, baseline, args.max_drop)
    for p in problems:
        print(f"fail: {p}")
    if not problems:
        print("pass")
    return int(bool(problems))


if __name__ == "__main__":
    raise SystemExit(main())
