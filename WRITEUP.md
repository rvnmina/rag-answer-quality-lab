# What failed and why (one page)

**Setup.** 27 PEPs, 42 hand-labelled questions (26 factoid, 7 paraphrase, 4 confusable,
5 unanswerable), an offline extractive RAG system, 29 configurations. Recommended config:
hit@1 0.97, evidence@5 0.95, answer accuracy 0.68, correct refusals 0.80, faithfulness 1.00.

**1. The reader, not the retriever, is the bottleneck.** Retrieval finds the right PEP for 97%
of questions and the chunk holding the answer for 95%, yet only 68% of answers are correct.
Of the 12 answerable failures in the recommended config, 7 retrieved the right PEP and then
picked the wrong sentence, 4 refused (3 of them with the answer sitting in a retrieved chunk),
and only 1 was a retrieval miss. Example: *"Which environment variable disables the extra position
information in tracebacks?"* The answer is a bullet, "A new environment variable:
PYTHONNODEBUGRANGES", which shares only two words with the question, while a nearby sentence
repeats "extra information" and wins. Same pattern for the WSGI `environ, start_response`
question and the `__await__` question. Word-overlap scoring rewards sentences that *echo* the
question, not sentences that *answer* it. Fix: a cross-encoder reranker or an LLM reader.

**2. Vocabulary mismatch defeats lexical retrieval.** *"Nickname for the := operator"* (source
says "walrus operator"), *"nicknamed after a dessert"* (source: "pie-decorator"), *"hand off
part of its work to another generator"* (source: "delegating to a subgenerator") all fail or
abstain: no shared words, so no lexical method can connect them. Paraphrase accuracy is 3 of 7
versus 20 of 26 for factoids. This is exactly what dense embeddings are for; `--dense` is wired
in but could not be measured here (no model download in the build sandbox).

**3. The tokenizer silently deleted the most important tokens.** A standard `\w+` tokenizer
turns `:=`, `@`, `|=` and `**` into nothing, so questions about operators lose their key term.
Keeping operator tokens lifted hit@5 from 0.97 to 1.00. Stemming fixed word-form misses
("naming" vs. "names", "underscore" vs. "underscores") and lifted answer accuracy from 0.57 to
0.68, but it also made one unanswerable question look answerable (see 5). Both fixes cost
almost nothing at runtime (median 1.8 ms to 2.0 ms per question).

**4. Near-duplicate documents confuse ranking.** *"Which PEP lets you write `list[int]`
instead of `typing.List[int]`?"* (PEP 585) returns PEP 604, whose examples literally contain
`List[int]`. Four typing PEPs share almost all their vocabulary; only the *intent* differs.
Two f-string PEPs (498, 701) cause the same problem. Metadata-aware retrieval (filter by
title) or a reranker that reads the question as a whole would help.

**5. Abstention by coverage is a blunt instrument.** The system refuses when the best sentence
covers too little of the question. The threshold sweep shows a hard trade-off: 0.0 answers
everything (accuracy 0.73, refuses 0 of 5 unanswerable), 0.6 refuses everything doubtful
(0.62, refuses 5 of 5). No threshold is clean, because the distributions overlap: the
unanswerable *"Which NumPy version first supported @?"* reaches coverage 0.56 (PEP 465 talks
about NumPy and `@` at length; it just never gives a version), higher than the correctly answered
Zen-of-Python question (0.53). Topic overlap is not evidence that the *specific fact* is present. An answer
needs a check that the question's *focus* (here, a version number) appears in the evidence.

**6. A faithfulness score of 1.00 means little on its own.** The extractive reader copies
sentences, so it is faithful by construction; the interesting question is whether the judge
would notice if it were not. Injecting errors into the real answers of the best-scoring configuration (the table in
`results/results.md`) shows the lexical judge catches 100% of changed numbers and swapped
identifiers (the most damaging errors in technical docs), 72% of inserted negations (it misses
them when the source sentence already contains another negation), but only 11% of swapped
ordinary words, because it allows 20% unmatched words to tolerate paraphrase. Requiring 100%
word support catches 94% with zero false alarms on extractive answers, but would wrongly flag
every paraphrasing LLM answer. On the recommended configuration's answers the judge also missed
1 of 8 number changes: a list marker "1." became "4.", and "4" occurs elsewhere in the same
chunk. The check asks whether a number is in the source, not whether it belongs to that claim. So: strict lexical
judge for extractive systems; an LLM-based judge, itself validated with this same
injection test, for generative ones.

**Limitations.** 42 questions is small (one question = 2.4 points of overall accuracy), the
questions and thresholds come from the same author and the same set (these are dev-set
numbers), keyword matching can miss correct answers phrased differently, and there are only 5
unanswerable questions. Next steps in priority order: a held-out question set written after
tuning, a reranker or LLM reader (failure 1), dense retrieval (failure 2), more unanswerable
"near-miss" questions (failure 5), and calibrating an LLM judge against human labels.
