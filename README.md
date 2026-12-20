# RAG Answer Quality Lab

A small retrieval-augmented question-answering (RAG) system over **27 Python Enhancement
Proposals (PEPs)**, plus an **evaluation harness** that measures retrieval hit-rate, answer
accuracy, refusal behaviour and **answer faithfulness**, and even checks the faithfulness
judge itself by injecting fake hallucinations.

Everything runs **offline on a laptop in about 15 seconds**. No API key, GPU or model download
is needed. An optional embedding retriever plugs into the same interfaces.

| Deliverable | Where |
|---|---|
| RAG Q&A system | `rag/` package + `ask.py` command-line tool |
| Eval script | `eval/run_eval.py` |
| Results table | `results/results.md` (plus `summary.csv`, `per_question.jsonl`) |
| One-page write-up of what failed and why | `WRITEUP.md` |
| Run steps (terminal and PyCharm) | this README |

## Headline results

Recommended configuration (`hybrid-c200-k5+sym+stem-a0.4`): hybrid BM25 + TF-IDF retrieval,
200-word chunks, top 5 chunks, operator-aware tokens, stemming, abstain below 40% coverage.

| Metric | Plain baseline | Recommended | What it means |
|---|---|---|---|
| Retrieval hit@1 | 0.89 | **0.97** | the right PEP is the top-ranked chunk |
| Retrieval hit@5 | 0.97 | **0.97** | the right PEP is somewhere in the top 5 |
| MRR | 0.93 | **0.97** | mean reciprocal rank of the first correct chunk |
| Evidence@5 | 0.92 | **0.95** | the retrieved chunk actually contains the answer |
| Answer accuracy (37 answerable) | 0.57 | **0.68** | answered, and the answer contains the gold facts |
| Correct refusals (5 unanswerable) | 1.00 | **0.80** | said "I don't know" when the corpus has no answer |
| Overall accuracy (42 questions) | 0.62 | **0.69** | correct answers + correct refusals |
| Faithfulness | 1.00 | **1.00** | answer sentences supported by the chunk they cite |

Baseline = `hybrid-c200-k5-a0.5` (same retriever, plain tokenizer). The full sweep of 29
configurations is in [`results/results.md`](results/results.md). The main lesson, explained in
[`WRITEUP.md`](WRITEUP.md): **retrieval is nearly solved on this corpus (97%), but the answer
step loses about 30 points**, and a lexical faithfulness score of 1.00 is only meaningful
because we separately showed the judge catches 100% of injected number and identifier errors.

## Quick start (terminal, macOS / Linux / Windows)

Requires Python 3.9 or newer (tested on 3.9 and 3.13).

```bash
cd rag-answer-quality-lab
python3 -m venv .venv                 # create an isolated environment
source .venv/bin/activate             # Windows: .venv\Scripts\activate
pip install -r requirements.txt       # numpy, scikit-learn, snowballstemmer, pytest

python -m pytest -q                   # 15 unit tests, ~2 seconds
python eval/run_eval.py               # full evaluation sweep, ~15 seconds, writes results/
python ask.py "What is the maximum line length in PEP 8?"   # ask one question
python ask.py                         # interactive mode; empty line quits
```

Useful options:

```bash
python eval/run_eval.py --quick                  # only the recommended configuration
python ask.py --show-context "How do I merge two dicts?"   # print the retrieved chunks too
python ask.py --retriever bm25 --k 3 "..."       # try another retriever / depth
python scripts/download_corpus.py --force        # re-download the 27 PEPs from python/peps
```

## Running in PyCharm (step by step)

1. **Open the project**: *File > Open...* and choose the `rag-answer-quality-lab` folder
   (the one that contains `README.md`). Choose *Trust Project* if asked.
2. **Create an interpreter**: *PyCharm > Settings* (macOS) or *File > Settings* (Windows/Linux)
   > *Project: rag-answer-quality-lab* > *Python Interpreter* > *Add Interpreter* >
   *Add Local Interpreter* > *Virtualenv Environment* > *New*, base interpreter Python 3.9+,
   location `.venv` inside the project. Click OK.
3. **Install the requirements**: open `requirements.txt`; PyCharm shows a yellow banner
   *Install requirements*, click it. (Or open the *Terminal* tab at the bottom, which already
   uses the `.venv`, and run `pip install -r requirements.txt`.)
4. **Use pytest as the test runner**: *Settings > Tools > Python Integrated Tools >
   Default test runner: pytest*.
5. **Run the tests**: right-click the `tests` folder > *Run 'pytest in tests'*. You should see
   15 green tests.
6. **Run the evaluation**: right-click `eval/run_eval.py` > *Run 'run_eval'*. The console prints
   one line per configuration; open `results/results.md` afterwards (PyCharm renders Markdown;
   use the preview button at the top right of the editor).
7. **Ask questions**: right-click `ask.py` > *Run 'ask'*. With no parameters it starts the
   interactive mode in the Run console. To pass a question, edit the run configuration
   (*Run > Edit Configurations... > ask*) and put your question in *Script parameters*, for
   example `"Which exception does zip raise with strict=True?"`.
8. **Working directory**: every script finds its files relative to its own location, so any
   working directory works. You do not need to mark folders as *Sources Root* either.
9. **Debugging tip**: put a breakpoint inside `ExtractiveGenerator.__call__` in
   `rag/generate.py` and debug `ask.py`; you can watch every candidate sentence's coverage
   score and see exactly why an answer was chosen or refused.

## Project layout

```
rag-answer-quality-lab/
├── README.md                  you are here
├── WRITEUP.md                 one-page analysis: what failed and why
├── requirements.txt           dependencies (optional extras commented out)
├── ask.py                     command-line Q&A (one question or interactive)
├── rag/                       the RAG system
│   ├── text.py                tokenizer (operator tokens, stemming), sentence splitter
│   ├── corpus.py              load PEP .rst files, clean markup, section-aware chunking
│   ├── retrieve.py            BM25, TF-IDF, Hybrid (RRF), optional Dense + HybridDense
│   ├── generate.py            extractive answer generator with abstention
│   ├── faithfulness.py        lexical faithfulness judge
│   └── pipeline.py            Config + RAG class that wires everything together
├── eval/
│   └── run_eval.py            evaluation harness: metrics, sweep, judge sanity check, report
├── data/
│   ├── corpus/                27 PEP source files (public domain / CC0)
│   └── eval_questions.jsonl   42 labelled questions
├── results/
│   ├── results.md             all tables + every failure of the best configuration
│   ├── summary.csv            one row per configuration
│   └── per_question.jsonl     one row per (configuration, question)
├── scripts/download_corpus.py re-fetch the corpus from github.com/python/peps
└── tests/test_rag.py          15 unit tests
```

## How the system works

```
question
   │
   ▼
tokenize ──► retrieve top-k chunks ──► score every sentence ──► coverage < threshold? ──► "I don't know"
(text.py)    (retrieve.py:               of those chunks           (generate.py)                │ no
              BM25 + TF-IDF, fused        by idf-weighted                                        ▼
              with RRF)                   question coverage                       best 1-2 sentences, each with
                                          (generate.py)                           "PEP n (title):" + [chunk-id] citation
```

**Corpus** (`rag/corpus.py`). 27 PEPs (about 116,000 words) chosen to include near-duplicates
that make retrieval hard: four typing PEPs (484, 585, 604, 695), two f-string PEPs (498, 701),
two operator PEPs (465 `@`, 584 `|`). Each file's header (PEP number, title, status, Python
version) becomes a synthetic first sentence, so "which PEP / which version" questions are
answerable. reStructuredText markup is stripped; References/Footnotes/Copyright sections are
dropped.

**Chunking**. Sliding windows of 200 words with 25% overlap that never cross a section
heading. Paragraph and bullet breaks are kept so the sentence splitter works. Every chunk
starts with `[PEP 572: Assignment Expressions > Syntax and semantics]`, which helps retrieval
(the title words are searchable) and makes citations self-explanatory.

**Tokenizer** (`rag/text.py`). Lower-cased words minus stopwords, with two switches that the
evaluation showed to matter: `symbols` keeps Python operators (`:=`, `@`, `|=`, `**`, `!r`) that
a normal tokenizer deletes, and `stem` merges word forms (`naming`/`names` -> `name`).

**Retrieval** (`rag/retrieve.py`). BM25 (written from scratch with an inverted index), TF-IDF
cosine over words and word pairs (scikit-learn), and a Hybrid that fuses both with Reciprocal
Rank Fusion: each chunk scores `1/(60 + rank)` in each list. RRF uses ranks, not scores, so the
two retrievers never need score calibration.

**Answer generation** (`rag/generate.py`). An extractive reader: for every sentence in the
retrieved chunks it computes the share of the question's idf weight that the sentence (plus
its chunk's title/section) covers, applies small penalties (lower-ranked chunk, very long
sentence, code fragment), and returns the best one or two sentences verbatim with citations.
If the best sentence covers less than 40% of the question, it **abstains**. Because it copies
sentences, it cannot invent facts; its failure mode is picking the wrong sentence.

**Optional**: `--dense` adds an embedding retriever (`pip install fastembed`; downloads
`BAAI/bge-small-en-v1.5` from Hugging Face on first use). It was not part of the reported
numbers because the build environment had no Hugging Face access; the plumbing is
unit-tested with a fake model.

## How the evaluation works

**Question set** (`data/eval_questions.jsonl`): 42 hand-written questions, each with the gold
PEP(s) and answer keywords that were automatically verified to occur in the gold PEP.

| Type | n | What it tests |
|---|---|---|
| factoid | 26 | direct facts ("What is the maximum line length...?" -> `79`) |
| paraphrase | 7 | different wording from the source ("nickname for :=" vs. "walrus operator") |
| confusable | 4 | answers in one of several near-identical PEPs ("Which PEP lets you write `list[int]`?") |
| unanswerable | 5 | plausible Python questions the corpus cannot answer; the right output is a refusal |

**Metrics** (all in `eval/run_eval.py`):

* **hit@1 / hit@k**: a chunk from the gold PEP is ranked first / in the top k. This is the
  "retrieval hit-rate" from the brief. **MRR** rewards ranking it higher.
* **evidence@k**: a retrieved chunk from the gold PEP contains every answer keyword. Stricter
  than hit@k: the right document AND the right part of it.
* **answer_acc**: on answerable questions, the system answered and the answer (with citation
  ids removed, so `[pep-0585#3]` cannot count as saying "585") contains every keyword.
* **abstain_unans**: on unanswerable questions, the system refused. **overall_acc** combines
  both over all 42 questions.
* **faithfulness**: share of answer sentences supported by the chunk(s) they cite, according
  to the judge in `rag/faithfulness.py`. A sentence is supported only if (1) every number,
  snake_case identifier and CamelCase name in it appears in the cited chunk, (2) at least 80% of
  its words appear there, and (3) its negation matches the source sentence it aligns with.
* **Judge sanity check**: a faithfulness score is only as good as the judge, and a judge that
  never flags anything would also report 1.00. So the harness injects four kinds of fake
  hallucination into every real answer (changed number, swapped identifier, swapped word,
  inserted "not") and reports how many the judge catches, and how many clean answers it flags
  by mistake.

**Sweep**: five groups that each change one thing (retriever x chunk size; tokenizer fixes;
k; abstention threshold; optional dense), 29 configurations in total.

## Selected results (full tables in `results/results.md`)

Tokenizer fixes (hybrid retriever, chunk 200, k 5, abstain 0.5):

| Tokenizer | hit@1 | hit@5 | evidence@5 | answer_acc | abstain_unans | overall |
|---|---|---|---|---|---|---|
| plain | 0.89 | 0.97 | 0.92 | 0.57 | 1.00 | 0.62 |
| + operator symbols | 0.92 | 1.00 | 0.92 | 0.57 | 1.00 | 0.62 |
| + stemming | 0.95 | 0.95 | 0.95 | 0.68 | 0.80 | 0.69 |
| + both | **0.97** | 0.97 | **0.95** | **0.68** | 0.80 | **0.69** |

How many chunks to retrieve (hybrid, both fixes): k=1 gives evidence 0.73 / accuracy 0.59;
k=3 gives 0.86 / 0.65; k=5 gives 0.95 / 0.68; k=10 gives 0.97 / 0.68 (no further gain, 30% slower).

Abstention threshold (answer more vs. refuse more):

| threshold | 0.0 | 0.3 | 0.35 | **0.4** | 0.5 | 0.6 |
|---|---|---|---|---|---|---|
| answer_acc | 0.73 | 0.73 | 0.73 | **0.68** | 0.68 | 0.62 |
| abstain_unans | 0.00 | 0.20 | 0.60 | **0.80** | 0.80 | 1.00 |
| overall_acc | 0.64 | 0.67 | 0.71 | **0.69** | 0.69 | 0.67 |

0.35 scores one question higher overall, but answers 2 of the 5 unanswerable questions; with
only 5 unanswerable questions, and thresholds tuned on the same set, the safer 0.4 is the default.

Faithfulness-judge sanity check (errors injected into the real answers of the best-scoring
configuration, threshold 0.35, as reported in `results/results.md`):

| injected error | n | caught (default judge) | caught (strict judge, 100% word precision) |
|---|---|---|---|
| changed number | 8 | 1.00 | 1.00 |
| swapped identifier | 8 | 1.00 | 1.00 |
| swapped ordinary word | 36 | 0.11 | 0.94 |
| inserted "not" | 25 | 0.72 | 0.72 |
| none (false alarms on clean answers) | 38 | 0.00 | 0.00 |

## Adding your own documents or questions

* **Documents**: drop more `.rst` (or plain text saved as `.rst`) files into `data/corpus/`.
  A first block of `Key: value` lines followed by a blank line is read as the header (needs at
  least `Title:`; `PEP:` is used for attribution).
* **Questions**: add lines to `data/eval_questions.jsonl`:
  `{"id": "q43", "type": "factoid", "question": "...", "gold_docs": ["pep-0008"], "answer_keywords": ["..."]}`.
  Use `"gold_docs": []` and `"answer_keywords": []` for an unanswerable question.
* Run `python eval/run_eval.py` again; the tables regenerate.

## Data and licence

The corpus is 27 PEP source files from [github.com/python/peps](https://github.com/python/peps).
PEPs are placed in the public domain or under CC0-1.0, so they can be redistributed here.
The code in this repository is yours to use under any licence you choose (MIT suggested).
