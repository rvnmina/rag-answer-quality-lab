"""Text utilities shared by retrieval, generation and evaluation.
Everything in this lab is lexical (no neural model is required), so the way text is turned
into tokens matters a lot. Two optional switches exist because they fixed two failure modes
that the eval harness found:
* symbols - keep operator tokens such as ":=", "|=", "**", "@" and "!r". A plain \\w+
  tokenizer silently deletes them, so "what is the := operator called?" loses its key term.
* stem - reduce words to their Snowball stem ("naming"/"names" -> "name",
  "nicknamed"/"nickname" -> "nicknam") so different forms of a word still match.
The switches are global (set once per configuration with `configure`) and can be overridden
per call. The faithfulness judge always passes both switches OFF, so its verdicts do not
change when the system under test changes.
"""
from __future__ import annotations
import re
STOPWORDS = set("""a an the of to in on for and or is are was were be been being it its this that these those
with as by at from which what when where who whom how why can could should would will shall may might must do does did
not no yes if then else than so such into about over under any all each other some more most only own same too very
i me my we our you your he she they them their there here up down out off again further once also just pep python""".split())
_WORD = re.compile(r"[A-Za-z0-9_]+")
_WORD_SYM = re.compile(r"[A-Za-z0-9_]+|:=|\|=|\*\*|->|!r|!s|!a|@|\|")
_CRIT = re.compile(r"\d+(?:\.\d+)*|[A-Za-z]*_[A-Za-z0-9_]+|[A-Z][a-z]+[A-Z]\w*")
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(`\"'])|\n\s*\n")
_CONFIG = {"symbols": False, "stem": False}
_STEMMER = None
_STEM_CACHE: dict = {}
def configure(symbols: bool = False, stem: bool = False) -> None:
    """Set the global tokenizer switches used by the retrievers and the generator."""
    _CONFIG["symbols"] = symbols
    _CONFIG["stem"] = stem
def current_config() -> dict:
    return dict(_CONFIG)
def _stem(word: str) -> str:
    global _STEMMER
    if word not in _STEM_CACHE:
        if _STEMMER is None:
            import snowballstemmer
            _STEMMER = snowballstemmer.stemmer("english")
        _STEM_CACHE[word] = _STEMMER.stemWord(word)
    return _STEM_CACHE[word]
def tokens(text: str, symbols: bool | None = None, stem: bool | None = None) -> list[str]:
    """Lower-cased word tokens (optionally with operator symbols, optionally stemmed)."""
    symbols = _CONFIG["symbols"] if symbols is None else symbols
    stem = _CONFIG["stem"] if stem is None else stem
    pattern = _WORD_SYM if symbols else _WORD
    toks = [t.lower() for t in pattern.findall(text)]
    if stem:
        toks = [_stem(t) if t.isalpha() else t for t in toks]
    return toks
def content_tokens(text: str, symbols: bool | None = None, stem: bool | None = None) -> list[str]:
    """Tokens minus stopwords and 1-character words (operator symbols are kept)."""
    out = []
    for t in tokens(text, symbols, stem):
        if t in STOPWORDS:
            continue
        if len(t) > 1 or not t.isalnum():
            out.append(t)
    return out
def critical_tokens(text: str) -> set[str]:
    """Numbers, snake/dunder identifiers and CamelCase names, lower-cased, edge underscores stripped."""
    out = set()
    for m in _CRIT.finditer(text):
        tok = m.group(0).lower().strip("_")
        if tok:
            out.add(tok)
    return out
def sentences(text: str) -> list[str]:
    """Split text into sentences, collapsing whitespace and dropping fragments under 15 characters."""
    out = []
    for s in _SENT.split(text):
        s = " ".join(s.split())
        if len(s) >= 15:
            out.append(s)
    return out