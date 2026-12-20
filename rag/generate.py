from __future__ import annotations
import math
from dataclasses import dataclass, field
from .corpus import Chunk
from .text import content_tokens, sentences
ABSTAIN = "I don't know based on the provided documents."
_CODE_CHARS = set("=()[]{}:#<>*")
@dataclass
class Answer:
    text: str
    abstained: bool
    citations: list = field(default_factory=list)
    debug: dict = field(default_factory=dict)
def looks_like_code(s: str) -> bool:
    if ">>>" in s or "def " in s:
        return True
    symbol_share = sum(ch in _CODE_CHARS for ch in s) / max(1, len(s))
    return symbol_share > 0.06
class ExtractiveGenerator:
    name = "extractive"
    def __init__(self, chunks: list[Chunk], max_sentences: int = 2, abstain_below: float = 0.5):
        self.max_sentences = max_sentences
        self.abstain_below = abstain_below
        df: dict = {}
        for c in chunks:
            for t in set(content_tokens(c.text)):
                df[t] = df.get(t, 0) + 1
        self.n = len(chunks)
        self.df = df
    def idf(self, t: str) -> float:
        return math.log(1 + self.n / (1 + self.df.get(t, 0)))
    def __call__(self, question: str, hits) -> Answer:
        q = set(content_tokens(question))
        q_mass = sum(self.idf(t) for t in q) or 1.0
        cands = []
        for rank, (chunk, _) in enumerate(hits):
            header, _, body = chunk.text.partition("] ")
            head_terms = set(content_tokens(header))
            for s in sentences(body):
                st = set(content_tokens(s))
                covered = q & (st | head_terms)
                cov = sum(self.idf(t) for t in covered) / q_mass
                score = cov
                score -= 0.03 * rank
                score -= 0.002 * max(0, len(st) - 40)
                score -= 0.15 if looks_like_code(s) else 0.0
                cands.append((score, cov, s, chunk))
        if not cands:
            return Answer(ABSTAIN, True, debug={"coverage": 0.0})
        cands.sort(key=lambda x: -x[0])
        best_cov = cands[0][1]
        if best_cov < self.abstain_below:
            return Answer(ABSTAIN, True, debug={"coverage": best_cov})
        picked = []
        seen = set()
        for score, cov, s, chunk in cands:
            if s in seen or cov < 0.6 * best_cov:
                continue
            if picked and looks_like_code(s):
                continue
            picked.append((s, chunk))
            seen.add(s)
            if len(picked) == self.max_sentences:
                break
        parts = []
        for s, c in picked:
            pep = c.text[1:].split(":", 1)[0]
            parts.append(f"{pep} ({c.title}): {s} [{c.chunk_id}]")
        text = " ".join(parts)
        return Answer(text, False, [c.chunk_id for _, c in picked], {"coverage": best_cov})
GENERATORS = {"extractive": ExtractiveGenerator}