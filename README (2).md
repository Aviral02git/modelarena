# ModelArena

A retrieval evaluation harness for Indian financial regulation. It answers one
question with a number instead of an opinion: **which retrieval configuration
actually finds the paragraph a compliance question needs, in RBI's Master
Directions?**

The finding, in three sentences. Keyword search looks excellent (0.933 recall@5)
only while the question echoes the document's own words, and drops to 0.200 the
moment the same fact is asked in different words. Dense retrieval does not close
that gap on a corpus this token-heavy: a general-purpose embedding model does not
know what NOFHC, MTA or CCF mean, and it scores 0.183 on the paraphrased half,
worse overall than keyword search. A cross-encoder reranker is the only thing that
buys paraphrase recall (0.383, a 92% relative lift over keyword search), and it
charges 2.5 seconds per query for it.

## Headline result

| config | recall@5 | recall@10 | doc recall@5 | MRR@10 | p50 | lexical R@5 | paraphrase R@5 |
|---|---|---|---|---|---|---|---|
| bm25 | 0.558 | 0.650 | 0.683 | 0.442 | 26 ms | 0.917 | 0.200 |
| bm25_and | 0.042 | 0.042 | 0.050 | 0.036 | 3 ms | 0.083 | 0.000 |
| bm25_expanded | 0.567 | 0.650 | 0.692 | 0.454 | 28 ms | 0.933 | 0.200 |
| dense_minilm | 0.433 | 0.492 | 0.567 | 0.302 | 8 ms | 0.683 | 0.183 |
| hybrid_rrf | 0.492 | 0.583 | 0.675 | 0.416 | 21 ms | 0.767 | 0.217 |
| hybrid_rerank | 0.525 | 0.542 | 0.700 | 0.451 | 357 ms | 0.767 | 0.283 |
| hybrid_rerank40 | 0.575 | 0.667 | 0.717 | 0.495 | 2489 ms | 0.767 | 0.383 |
| bm25_chunk790 | 0.508 | 0.608 | 0.675 | 0.406 | 32 ms | 0.833 | 0.183 |

Two columns carry the argument: `lexical R@5` reuses the document's vocabulary,
`paraphrase R@5` asks the same 60 facts without it. Every configuration looks
respectable on the first and falls apart on the second, and the ordering of the
configurations is completely different across the two.

## Chunk size is a decision, not a default

`bm25_chunk790` is the same retriever on the first index I built, with 790-character
chunks instead of 1,600. It loses 5 points of recall@5 (0.508 against 0.558).
Regulatory answers are multi-clause: a 790-character window often cuts off the
sentence that carries the qualifier, so the answering passage is not a coherent
retrievable unit. The 1,600-character index is the one every other row uses.

## How it works

```
data/manifest.json   371 documents: id, title, dates, page URL, PDF URL, size, hash
data/questions.json  120 verified questions: document, question, answer span, split
data/index.sqlite    chunks + FTS5 index, built in about 3 seconds
harness/             retrievers (bm25, dense, rrf, rerank) + the scorer
configs/             one JSON file per configuration
results/             one JSON per run + REPORT.md
scripts/             fetch, verify, build, embed, report
```

1. `scripts/fetch_corpus.py` reads the RBI Master Directions listing and writes
   the manifest. Nothing is scraped by hand and no corpus file is committed: the
   text is rebuilt from the source on setup.
2. `scripts/fetch_pages.py` pulls each master direction page and extracts the body.
3. `scripts/build_index.py` chunks at ~790 characters with 150 characters of
   overlap and builds the SQLite FTS5 index.
4. `data/questions.json` is the golden set. `scripts/verify_questions.py` checks
   every answer span against the source text and drops anything that does not
   appear there. A question whose answer cannot be pointed at does not survive.
5. `harness/run_eval.py --config configs/<name>.json` scores one configuration.

A retrieval is scored as a hit only if the chunk carrying the answer appears in
the top *k*. Right document with the wrong paragraph is a miss, because that is
what a compliance reader experiences.

## Run it

```
python3 scripts/setup.py            # fetch, extract, index, verify, score every config
python3 harness/run_eval.py --config configs/bm25.json     # one configuration
python3 scripts/eval_report.py      # rebuild results/REPORT.md
```

No API key, no GPU, no paid service. Python 3.10+, the standard library, and
`fastembed` for the dense configurations (ONNX, CPU). Everything else is SQLite.

## Configurations

| name | what it does | why it is here |
|---|---|---|
| `bm25` | FTS5, OR over question terms, stopwords removed | the baseline every claim is measured against |
| `bm25_and` | strict AND over all terms | tests the obvious idea that more precision helps |
| `bm25_expanded` | OR plus a hand-written domain synonym table (ARC, NOFHC, MTA, CCF, ...) | cheap way to close vocabulary gaps |
| `dense_minilm` | all-MiniLM-L6-v2 embeddings, cosine | semantic matching without keyword overlap |
| `hybrid_rrf` | reciprocal rank fusion of BM25 and dense | does fusion beat either parent |
| `hybrid_rerank` | hybrid candidates reranked by a cross-encoder | does a second-stage reader fix the ordering |

## Metrics

- **recall@k**: share of questions whose answering passage is in the top *k*.
- **doc recall@5**: share where the right document appears, even if the passage
  does not. The gap between this and recall@5 is retrieval ordering inside a
  document, which is the hard part.
- **MRR@10**: mean reciprocal rank of the first answering passage.
- **p50 / p95 latency**: wall-clock per query on one CPU core.
- **zero-result rate**: share of queries that returned nothing.

## What did not work

- **Strict AND** (`bm25_and`): requiring every question term empties 94% of queries and drops recall@5 to 0.042. Obvious idea, clean failure, kept in the repo.
- **Dense retrieval on its own** (`dense_minilm`): 0.433 overall against BM25's 0.558, and no better on the paraphrase split. A general-purpose embedding model does not know what NOFHC, MTA or CCF mean, and the corpus is dense with exactly those tokens.
- **Reciprocal rank fusion** (`hybrid_rrf`): 0.492, worse than the BM25 parent. Fusing a weaker retriever with a stronger one pulls the ranking down; the fusion gained 0.017 on the paraphrase split and lost 0.066 on the lexical one.
- **Domain synonym expansion** (`bm25_expanded`): plus 1.7 points overall, plus 1.6 on the lexical split, and zero on the paraphrase split. It helps the case that was already working.
- **Cross-encoder reranking at depth 6** (`hybrid_rerank`): best paraphrase recall, worst latency, and it cannot recover a passage the first stage never surfaced. Reranking 40 candidates instead of 6 is the obvious next experiment; it did not fit in this run's compute budget, and reporting it as done would be a lie.

## Limits

- One regulator. SEBI circulars, and state-level rules, are not in this corpus.
- 41 documents out of 371 carry the golden set. Coverage is by topic, not random.
- Two phrasings per fact, not two independent question writers.
- One machine, one CPU core: latency numbers are absolute for this box, not a
  benchmark against a production stack.
- The corpus is fetched, not vendored. If RBI restructures its listing, the
  manifest is what changes first.
