# hybrid-rag-eval-gate

Fails a build when a search system starts returning worse results.

Python 3.12 or newer. Nothing else to install, except pytest for the tests.

## Use

```
python -m rag_gate examples/dataset.json --save scores.json
python -m rag_gate examples/dataset.json --mode words --baseline scores.json
```

```
hybrid, 8 questions, top 3: recall 1.00, mrr 0.94
words, 8 questions, top 3: recall 0.88, mrr 0.62
fail: mrr is 0.62, the minimum is 0.70
```

Write your own documents and questions in the same JSON shape. The CI workflow in this repo runs the gate on every push.

## Limits

- Eight questions are a demo. A real test set needs many more.
- Letter groups stand in for an embedding model, so synonyms are not found. On this small set they do as well alone as the hybrid does.
- It measures search only, not whether a generated answer is true.

## Tests

```
pip install -r requirements.txt
pytest
```

[DEFENSE_NOTES.md](DEFENSE_NOTES.md) explains how it works.
