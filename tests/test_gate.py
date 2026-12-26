import json
from pathlib import Path

import pytest

from rag_gate.__main__ import main
from rag_gate.evaluator import Question, evaluate, gate
from rag_gate.search import HybridSearch

DATASET = Path(__file__).parents[1] / "examples" / "dataset.json"
DATA = json.loads(DATASET.read_text(encoding="utf-8"))
QUESTIONS = [Question(q["question"], frozenset(q["relevant"])) for q in DATA["questions"]]


def score(mode):
    return evaluate(HybridSearch(DATA["documents"], mode).search, QUESTIONS)


def test_metrics_by_hand():
    answers = {"a": ["x", "right"], "b": ["y"]}
    scores = evaluate(lambda q, k: answers[q],
                      [Question("a", frozenset({"right"})), Question("b", frozenset({"y", "z"}))])
    assert scores == {"recall": 0.75, "mrr": 0.75}


def test_hybrid_is_no_worse_than_words_alone():
    hybrid, plain = score("hybrid"), score("words")
    assert hybrid["recall"] >= plain["recall"] and hybrid["mrr"] >= plain["mrr"]


def test_rare_word_outranks_a_common_one():
    docs = {"a": "the cat", "b": "the dog", "c": "the zebra"}
    assert HybridSearch(docs, "words").search("the zebra")[0] == "c"


def test_typo_is_found_by_letters_but_not_by_words():
    docs = {"a": "library", "b": "garden"}
    assert HybridSearch(docs, "words").search("librery") == []
    assert HybridSearch(docs, "letters").search("librery")[0] == "a"


@pytest.mark.parametrize("query", ["", "???", "zzzz"])
def test_nothing_to_find(query):
    assert HybridSearch({"a": "library"}).search(query) == []


def test_no_documents():
    assert HybridSearch({}).search("x") == []


def test_gate_reasons():
    assert gate({"recall": 0.9}, {"recall": 0.8}) == []
    assert gate({"recall": 0.7}, {"recall": 0.8}) == ["recall is 0.70, the minimum is 0.80"]
    assert gate({"recall": 0.9}, {}, {"recall": 0.95}) == ["recall fell from 0.95 to 0.90"]
    assert gate({"recall": 0.93}, {}, {"recall": 0.95}) == []
    assert gate({}, {"recall": 0.8}) == ["recall was not measured"]


def test_question_without_an_answer_is_rejected():
    with pytest.raises(ValueError):
        evaluate(lambda q, k: [], [Question("a", frozenset())])


def test_cli(tmp_path):
    saved = tmp_path / "scores.json"
    assert main([str(DATASET), "--save", str(saved)]) == 0
    assert main([str(DATASET), "--baseline", str(saved)]) == 0
    saved.write_text('{"recall": 1.5}', encoding="utf-8")
    assert main([str(DATASET), "--baseline", str(saved)]) == 1
    assert main([str(tmp_path / "none.json")]) == 2
