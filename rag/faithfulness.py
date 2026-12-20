from __future__ import annotations
import re
from .text import content_tokens, critical_tokens, sentences, tokens

_HEADER = re.compile(r"^\[[^\]]*\]\s*", re.MULTILINE)
_NEGATION = re.compile(r"\b(?:not|no|never|cannot|none|neither|nor)\b|n't", re.IGNORECASE)
_CITE_GROUP = re.compile(r"((?:\s*\[[\w\-]+#\d+\])+)")
_CITE_ID = re.compile(r"[\w\-]+#\d+")


def split_cited(answer: str) -> list:
    out = []
    last = 0
    for m in _CITE_GROUP.finditer(answer):
        sent = answer[last:m.start()].strip()
        if sent:
            out.append((sent, _CITE_ID.findall(m.group(1))))
        last = m.end()
    tail = answer[last:].strip()
    if tail:
        out.append((tail, []))
    return out


def strip_citations(answer: str) -> str:
    return _CITE_GROUP.sub("", answer)


class LexicalJudge:
    name = "lexical"

    def __init__(self, min_precision: float = 0.8, check_negation: bool = True):
        self.min_precision = min_precision
        self.check_negation = check_negation

    def sentence_supported(self, sent: str, context: str) -> bool:
        ctx_low = context.lower()
        ctx_tokens = set(tokens(context, symbols=False, stem=False))
        for t in critical_tokens(sent):
            if t not in ctx_tokens and t not in ctx_low:
                return False
        ct = content_tokens(sent, symbols=False, stem=False)
        if ct:
            precision = sum(t in ctx_tokens for t in ct) / len(ct)
            if precision < self.min_precision:
                return False
        if self.check_negation and ct:
            claim = set(ct)
            body = _HEADER.sub("", context)
            candidates = sentences(body) or [body]

            def jaccard(c: str) -> float:
                toks = set(content_tokens(c, symbols=False, stem=False))
                return len(claim & toks) / (len(claim | toks) or 1)

            aligned = max(candidates, key=jaccard)
            if bool(_NEGATION.search(sent)) != bool(_NEGATION.search(aligned)):
                return False
        return True

    def score(self, answer: str, chunk_text: dict) -> dict:
        parts = split_cited(answer)
        all_ctx = "\n".join(chunk_text.values())
        verdicts = []
        for sent, cites in parts:
            if cites:
                ctx = "\n".join(chunk_text.get(c, "") for c in cites)
            else:
                ctx = all_ctx
            verdicts.append(self.sentence_supported(sent, ctx))
        invalid = sum(c not in chunk_text for _, cites in parts for c in cites)
        faithfulness = sum(verdicts) / len(verdicts) if verdicts else 1.0
        return {"faithfulness": faithfulness, "n_sentences": len(verdicts), "invalid_citations": invalid}


JUDGES = {"lexical": LexicalJudge}