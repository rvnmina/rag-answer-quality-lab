# RAG Answer Quality Lab

A small retrieval-augmented question answering (RAG) system over 27 Python PEPs, with an
evaluation harness that measures how good the retrieval and the answers actually are. It runs
fully offline — no API key, no GPU, no model download.

I built this to see how far a simple, lexical-only RAG pipeline can get on real technical
documents, and to measure *where* it breaks — the retrieval step or the answer step.

## What's inside

- `rag/` — the system: a tokenizer, a PEP loader + chunker, three retrievers (BM25, TF-IDF,
  and a hybrid of the two), an extractive answer generator that cites its source and refuses
  when it isn't confident, and a faithfulness checker.
- `ask.py` — ask questions from the command line.
- `eval/run_eval.py` — the evaluation harness: it sweeps different settings and writes the
  results tables.
- `data/` — 27 PEP source files and 42 labelled questions.
- `results/` — the generated metrics.
- `tests/` — unit tests.
- `WRITEUP.md` — one page on what failed and why.

## Setup

```
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running it

```
python -m pytest -q                                          # run the tests
python eval/run_eval.py                                      # evaluate, writes results/
python ask.py "What is the maximum line length in PEP 8?"    # ask one question
python ask.py                                                # interactive mode
```

In PyCharm: open the folder, point the interpreter at `.venv`, install the requirements from
the banner, then right-click `eval/run_eval.py` or `ask.py` and Run.

## Results

Recommended setup (hybrid retrieval, 200-word chunks, top 5, operator-aware tokens + stemming):

| Metric | Score |
|---|---|
| Retrieval hit@1 | 0.97 |
| Retrieval hit@5 | 0.97 |
| Answer accuracy (37 answerable) | 0.68 |
| Correct refusals (5 unanswerable) | 0.80 |
| Overall accuracy (42 questions) | 0.69 |
| Faithfulness | 1.00 |

Full tables, plus every question it got wrong, are in `results/results.md`.

## What I found

Retrieval is nearly solved on this corpus (97%), but the answer step is the real bottleneck —
the system usually finds the right PEP and then picks the wrong sentence from it. The two
changes that helped most were keeping operator tokens like `:=` and `@` (a normal tokenizer
throws them away) and stemming word forms. Paraphrased questions are the weak spot, since a
lexical system can't match words that aren't there. The full analysis is in `WRITEUP.md`.

## Data

The corpus is 27 PEPs from [github.com/python/peps](https://github.com/python/peps), which are
public domain / CC0. Re-fetch them any time with `python scripts/download_corpus.py`.
