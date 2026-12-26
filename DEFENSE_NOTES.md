# How it works

Fails a build when a search system starts returning worse results.

## What is hybrid search?

Two rankings, one by exact words (BM25) and one by letter groups, joined by position. Typos still match and rare words still count.

## Why join by position and not by score?

The two scores are on different scales. Reciprocal rank fusion only uses the order.

## What do recall and MRR say?

Recall: was the right passage in the top results? MRR: how near the top was it?
