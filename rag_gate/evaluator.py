def evaluate_rag_metrics(faithfulness: float, recall: float, threshold: float = 0.75) -> dict:
    passed = faithfulness >= threshold and recall >= threshold
    return {"passed": passed, "faithfulness": faithfulness, "recall": recall, "threshold": threshold}
