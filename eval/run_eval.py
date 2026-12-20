from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag.corpus import load_docs
from rag.faithfulness import JUDGES, split_cited, strip_citations
from rag.pipeline import RAG, Config
from rag.text import critical_tokens

CORRUPTIONS = ("number", "identifier", "word_swap", "negation")
_AUX = re.compile(r"\b(is|are|was|were|should|must|can|will|does|do|may)\b")
_SWAP_WORDS = ["asynchronous", "deprecated", "immutable", "recursive",
               "thread-safe", "optional", "mandatory", "private"]


def mean(xs) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def load_questions(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def has_keywords(text: str, keywords) -> bool:
    low = text.lower()
    return all(k.lower() in low for k in keywords)


def corrupt(answer: str, kind: str, rng: random.Random, vocab: list) -> str | None:
    parts = split_cited(answer)
    if not parts or not parts[0][1]:
        return None
    sent, cites = parts[0]
    prefix, sep, body = sent.partition("): ")
    if sep:
        prefix += sep
    else:
        prefix, body = "", sent
    bad = None
    if kind == "number":
        nums = re.findall(r"\b\d+(?:\.\d+)?\b", body)
        if nums:
            n = rng.choice(nums)
            if "." in n:
                major, minor = n.split(".")
                new = f"{major}.{int(minor) + 2}"
            else:
                new = str(int(n) + rng.choice([3, 7, 11]))
            bad = re.sub(rf"\b{re.escape(n)}\b", new, body, count=1)
    elif kind == "identifier":
        idents = re.findall(r"\b[A-Za-z]*_[A-Za-z0-9_]+\b|\b[A-Z][a-z]+[A-Z]\w*\b", body)
        if idents:
            old = rng.choice(idents)
            choices = [v for v in vocab if v.lower().strip("_") not in critical_tokens(body)]
            bad = body.replace(old, rng.choice(choices), 1)
    elif kind == "word_swap":
        words = re.findall(r"\b[a-z]{6,}\b", body)
        if words:
            bad = body.replace(rng.choice(words), rng.choice(_SWAP_WORDS), 1)
    elif kind == "negation":
        m = _AUX.search(body)
        if m:
            bad = body[:m.end()] + " not" + body[m.end():]
    if bad is None or bad == body:
        return None
    first = prefix + bad + "".join(f" [{c}]" for c in cites)
    rest = " ".join(s + "".join(f" [{c}]" for c in cs) for s, cs in parts[1:])
    return (first + " " + rest).strip()


def evaluate(rag: RAG, questions, judge, seed: int, vocab, strict_judge=None) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for q in questions:
        t0 = time.perf_counter()
        answer, hits = rag.ask(q["question"])
        latency = time.perf_counter() - t0
        gold = set(q["gold_docs"])
        answerable = bool(gold)
        docs = [c.doc_id for c, _ in hits]
        rank = next((i + 1 for i, d in enumerate(docs) if d in gold), None)
        evidence = answerable and any(
            c.doc_id in gold and has_keywords(c.text, q["answer_keywords"]) for c, _ in hits)
        if answerable:
            answer_text = strip_citations(answer.text)
            correct = (not answer.abstained) and has_keywords(answer_text, q["answer_keywords"])
        else:
            correct = answer.abstained
        row = {
            "id": q["id"], "type": q["type"], "question": q["question"], "answerable": answerable,
            "retrieved": [c.chunk_id for c, _ in hits], "gold_rank": rank, "evidence": evidence,
            "answer": answer.text, "abstained": answer.abstained, "correct": correct,
            "coverage": round(answer.debug.get("coverage", float("nan")), 3),
            "latency_s": round(latency, 4),
        }
        if not answer.abstained:
            ctx = {c.chunk_id: c.text for c, _ in hits}
            row.update(judge.score(answer.text, ctx))
            row["injections"] = {}
            row["injections_strict"] = {}
            if strict_judge is not None:
                row["faithfulness_strict"] = strict_judge.score(answer.text, ctx)["faithfulness"]
            for kind in CORRUPTIONS:
                bad = corrupt(answer.text, kind, rng, vocab)
                if bad:
                    row["injections"][kind] = judge.score(bad, ctx)["faithfulness"] < 1.0
                    if strict_judge is not None:
                        row["injections_strict"][kind] = strict_judge.score(bad, ctx)["faithfulness"] < 1.0
        rows.append(row)
    return rows


def summarise(rows) -> dict:
    ans = [r for r in rows if r["answerable"]]
    una = [r for r in rows if not r["answerable"]]
    answered = [r for r in rows if not r["abstained"]]
    inj = [v for r in rows for k, v in r.get("injections", {}).items() if k != "negation"]
    neg = [v for r in rows for k, v in r.get("injections", {}).items() if k == "negation"]
    latencies = sorted(r["latency_s"] for r in rows)
    return {
        "hit@1": mean([r["gold_rank"] == 1 for r in ans]),
        "hit@k": mean([r["gold_rank"] is not None for r in ans]),
        "mrr": mean([1 / r["gold_rank"] if r["gold_rank"] else 0.0 for r in ans]),
        "evidence@k": mean([r["evidence"] for r in ans]),
        "answer_acc": mean([r["correct"] for r in ans]),
        "abstain_unans": mean([r["abstained"] for r in una]),
        "overall_acc": mean([r["correct"] for r in rows]),
        "faithfulness": mean([r["faithfulness"] for r in answered]),
        "false_abstain": mean([r["abstained"] for r in ans]),
        "judge_catch": mean(inj),
        "judge_catch_neg": mean(neg),
        "p50_ms": 1000 * latencies[len(latencies) // 2],
    }


def fmt(v) -> str:
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return "n/a" if v != v else f"{v:.2f}"
    return str(v)


def md_table(records, cols) -> str:
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in records:
        lines.append("| " + " | ".join(fmt(r.get(c, "")) for c in cols) + " |")
    return "\n".join(lines)


def build_groups(args) -> dict:
    base = Config(symbols=False, stem=False, abstain=0.5, generator=args.generator)
    tuned = replace(base, symbols=True, stem=True)
    if args.quick:
        return {"Quick run (default config)": [replace(Config(), generator=args.generator)]}
    groups = {
        "1. Retriever x chunk size (plain tokenizer, k=5, abstain=0.5)":
            [replace(base, retriever=r, chunk=c) for r in ("bm25", "tfidf", "hybrid") for c in (100, 200, 400)],
        "2. Tokenizer fixes (chunk=200, k=5, abstain=0.5)":
            [replace(base, retriever=r, symbols=s, stem=st) for r in ("bm25", "tfidf", "hybrid")
             for s, st in ((False, False), (True, False), (False, True), (True, True))],
        "3. How many chunks to retrieve (hybrid, +sym+stem, abstain=0.5)":
            [replace(tuned, k=k) for k in (1, 3, 5, 10)],
        "4. Abstention threshold trade-off (hybrid, +sym+stem, k=5)":
            [replace(tuned, abstain=a) for a in (0.0, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6)],
    }
    if args.dense:
        groups["5. Dense retrieval (optional, bge-small-en-v1.5)"] = [
            replace(tuned, retriever=r, abstain=0.4) for r in ("dense", "hybrid_dense")
        ] + [replace(tuned, abstain=0.4)]
    return groups


def failure_reason(r: dict) -> str:
    if not r["answerable"]:
        return "answered an unanswerable question"
    if r["abstained"]:
        missing = "" if r["gold_rank"] else ", gold PEP not retrieved"
        return f"abstained (coverage {r['coverage']}){missing}"
    if not r["gold_rank"]:
        return "gold PEP not retrieved"
    return "right PEP retrieved, wrong sentence chosen"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Evaluate the PEP RAG system.")
    ap.add_argument("--corpus", default=str(ROOT / "data" / "corpus"))
    ap.add_argument("--questions", default=str(ROOT / "data" / "eval_questions.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--generator", default="extractive", choices=["extractive"])
    ap.add_argument("--judge", default="lexical", choices=list(JUDGES))
    ap.add_argument("--quick", action="store_true", help="evaluate only the default config")
    ap.add_argument("--dense", action="store_true", help="also evaluate the optional dense retriever (needs fastembed)")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args(argv)

    questions = load_questions(args.questions)
    docs = load_docs(args.corpus)
    judge = JUDGES[args.judge]()
    strict = JUDGES["lexical"](min_precision=1.0) if args.judge == "lexical" else None
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    done = {}
    group_records = {}
    for title, configs in build_groups(args).items():
        print(f"\n== {title}")
        group_records[title] = []
        for cfg in configs:
            if cfg.name not in done:
                try:
                    rag = RAG(docs, cfg)
                except Exception as e:
                    print(f"  skipped {cfg.name}: {e}")
                    continue
                vocab = sorted({t for c in rag.chunks for t in re.findall(r"\b[a-z]+_[a-z0-9_]+\b", c.text)})

                rows = evaluate(rag, questions, judge, args.seed, vocab, strict)
                rec = {"config": cfg.name, **cfg.as_dict(), "n_chunks": len(rag.chunks), **summarise(rows)}
                done[cfg.name] = (rec, rows)
                shown = ("hit@1", "hit@k", "evidence@k", "answer_acc", "abstain_unans",
                         "overall_acc", "faithfulness", "judge_catch")
                print("  " + f"{cfg.name:34s}" + "  ".join(f"{m}={fmt(rec[m])}" for m in shown))
            group_records[title].append(done[cfg.name][0])

    if not done:
        raise SystemExit("No configuration could be evaluated.")
    records = [rec for rec, _ in done.values()]
    best = max(records, key=lambda r: (r["overall_acc"], r["answer_acc"], r["hit@1"]))
    best_rows = done[best["config"]][1]

    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    with open(out / "per_question.jsonl", "w", encoding="utf-8") as f:
        for name, (_, rows) in done.items():
            for r in rows:
                f.write(json.dumps({"config": name, **r}) + "\n")

    cols = ["config", "n_chunks", "hit@1", "hit@k", "mrr", "evidence@k", "answer_acc", "abstain_unans",
            "overall_acc", "faithfulness", "judge_catch", "judge_catch_neg", "p50_ms"]
    n_ans = sum(bool(q["gold_docs"]) for q in questions)
    md = ["# Results", "",
          f"Corpus: {len(docs)} PEP documents. Questions: {len(questions)} ({n_ans} answerable, "
          f"{len(questions) - n_ans} unanswerable). Generator: `{args.generator}`. "
          f"Faithfulness judge: `{args.judge}`. Seed: {args.seed}.", "",
          "Column guide: hit@1 / hit@k = a chunk from the gold PEP is ranked first / in the top k; mrr = mean "
          "reciprocal rank of the first gold chunk; evidence@k = a retrieved gold-PEP chunk contains every answer "
          "keyword; answer_acc = answerable questions answered with all keywords; abstain_unans = unanswerable "
          "questions correctly refused; overall_acc = correct over all questions; faithfulness = share of answer "
          "sentences supported by their cited chunk; judge_catch = share of injected hallucinations (number, "
          "identifier, word swap) the judge flags; judge_catch_neg = same for injected negations.", ""]
    for title, recs in group_records.items():
        md += [f"## {title}", "", md_table(recs, cols), ""]

    by_type = {}
    for r in best_rows:
        by_type.setdefault(r["type"], []).append(r)
    type_recs = []
    for t, rs in sorted(by_type.items()):
        hit = mean([r["gold_rank"] is not None for r in rs]) if rs[0]["answerable"] else float("nan")
        type_recs.append({"type": t, "n": len(rs), "hit@k": hit, "correct": mean([r["correct"] for r in rs])})

    inj_recs = []
    for kind in CORRUPTIONS:
        vals = [r["injections"][kind] for r in best_rows if kind in r.get("injections", {})]
        strict_vals = [r["injections_strict"][kind] for r in best_rows if kind in r.get("injections_strict", {})]
        inj_recs.append({"injected error": kind, "n": len(vals), "caught (default judge)": mean(vals),
                         "caught (strict judge)": mean(strict_vals)})
    clean = [r for r in best_rows if not r["abstained"]]
    inj_recs.append({"injected error": "none (clean answers flagged = false alarms)", "n": len(clean),
                     "caught (default judge)": mean([r["faithfulness"] < 1.0 for r in clean]),
                     "caught (strict judge)": mean([r.get("faithfulness_strict", 1.0) < 1.0 for r in clean])})

    md += [f"## Best configuration: `{best['config']}`", "",
           "Chosen by overall_acc (then answer_acc, hit@1). Note: thresholds were picked on this same "
           "question set, so treat these as dev-set numbers.", "",
           md_table(type_recs, ["type", "n", "hit@k", "correct"]), "",
           "### Faithfulness-judge sanity check (hallucinations injected into this config's answers)", "",
           md_table(inj_recs, ["injected error", "n", "caught (default judge)", "caught (strict judge)"]), "",
           f"### Every failure in `{best['config']}`", ""]
    for r in best_rows:
        if not r["correct"]:
            md.append(f"- **{r['id']}** [{r['type']}] {failure_reason(r)}. Q: {r['question']}\n"
                      f"  A: {r['answer'][:300]}")
    (out / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nBest: {best['config']}  overall_acc={fmt(best['overall_acc'])}")
    print(f"Wrote {out / 'results.md'}, summary.csv, per_question.jsonl")
    return best


if __name__ == "__main__":
    main()
