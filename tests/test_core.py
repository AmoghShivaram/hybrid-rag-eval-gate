from rag_gate.evaluator import evaluate_rag_metrics

def test_rag_gate_pass():
    assert evaluate_rag_metrics(0.85, 0.80)["passed"] is True

def test_rag_gate_fail():
    assert evaluate_rag_metrics(0.60, 0.90)["passed"] is False
