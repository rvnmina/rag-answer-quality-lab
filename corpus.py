from __future__ import annotations
import re
from dataclasses import dataclass
from pathlib import Path
_UNDERLINE = re.compile(r"^([=\-~^\"'`#*+])\1{2,}\s*$")
_ROLE = re.compile(r":[a-z:]+:`([^`<]*?)(?:\s*<[^>]*>)?`")
_DIRECTIVE = re.compile(r"^\s*\.\. [\w:-]+::")
_OPTION = re.compile(r"^\s+:[\w-]+:(\s|$)")
_BULLET = re.compile(r"^\s*(?:[*\-+]|\d+\.|#\.)\s+")
SKIP_SECTIONS = {"references", "footnotes", "copyright"}
@dataclass
class Doc:
    doc_id: str
    title: str
    meta: dict
    body: str
@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str
def clean_rst(text: str) -> str:
    """Remove reStructuredText markup that hurts tokenisation, keep the words."""
    text = _ROLE.sub(r"\1", text)
    text = text.replace("``", "")
    text = re.sub(r"`([^`]+?)`_", r"\1", text)
    kept = []
    for line in text.splitlines():
        if _DIRECTIVE.match(line) or _OPTION.match(line):
            continue
        kept.append(line)
    return "\n".join(kept)
def parse_header(header: str) -> dict:
    """Parse 'Key: value' lines (with indented continuation lines) into a dict."""
    meta = {}
    key = None
    for line in header.splitlines():
        if line[:1].isspace() and key:
            meta[key] += " " + line.strip()
        elif ":" in line:
            key, val = line.split(":", 1)
            key = key.strip()
            meta[key] = val.strip()
    return meta
def load_docs(corpus_dir: str | Path) -> list[Doc]:
    """Read every *.rst file in `corpus_dir` into a Doc."""
    docs = []
    for path in sorted(Path(corpus_dir).glob("*.rst")):
        raw = path.read_text(encoding="utf-8")
        header, _, body = raw.partition("\n\n")
        meta = parse_header(header)
        title = meta.get("Title", path.stem).replace("``", "")
        intro = f"PEP {meta.get('PEP', '?')}: {title}. Status: {meta.get('Status', '?')}."
        if meta.get("Python-Version"):
            intro += f" Python-Version: {meta['Python-Version']}."
        docs.append(Doc(path.stem, title, meta, intro + "\n\n" + clean_rst(body)))
    if not docs:
        raise FileNotFoundError(f"No .rst files found in {corpus_dir}. Run scripts/download_corpus.py first.")
    return docs
def split_sections(body: str) -> list[tuple[str, str]]:
    """Return [(section_title, section_text)], detecting headings by their underline."""
    sections = []
    title = "Header"
    cur = []
    lines = body.splitlines()
    for i, line in enumerate(lines):
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if _UNDERLINE.match(line):
            continue
        is_heading = line.strip() and _UNDERLINE.match(nxt)
        if is_heading and len(nxt.strip()) >= len(line.strip()) - 1:
            sections.append((title, "\n".join(cur)))
            title, cur = line.strip(), []
            continue
        cur.append(line)
    sections.append((title, "\n".join(cur)))
    return [(t, s) for t, s in sections if s.strip() and t.lower() not in SKIP_SECTIONS]
def paragraphs(section_text: str) -> list[list[str]]:
    """Split a section into paragraphs (blank lines and bullet items start a new one);
    each paragraph is returned as a list of words."""
    paras = []
    cur = []
    for line in section_text.splitlines():
        if not line.strip() or _BULLET.match(line):
            if cur:
                paras.append(cur)
            cur = []
        cur.extend(line.split())
    if cur:
        paras.append(cur)
    return paras
def chunk_docs(docs: list[Doc], size: int = 200, overlap: int = 50) -> list[Chunk]:
    """Sliding windows of `size` words, `overlap` words shared between neighbours,
    never crossing a section boundary, paragraph breaks kept as blank lines."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    chunks = []
    for doc in docs:
        n = 0
        for sec_title, sec_text in split_sections(doc.body):
            words = []
            breaks = set()
            for para in paragraphs(sec_text):
                breaks.add(len(words))
                words.extend(para)
            if not words:
                continue
            step = size - overlap
            for start in range(0, max(1, len(words) - overlap), step):
                end = min(start + size, len(words))
                parts = []
                for i in range(start, end):
                    if i in breaks and i != start:
                        parts.append("\n\n")
                    parts.append(words[i])
                body = " ".join(parts).replace(" \n\n ", "\n\n")
                header = f"[PEP {doc.meta.get('PEP', '?')}: {doc.title} > {sec_title}]"
                chunk_id = f"{doc.doc_id}#{n}"
                chunks.append(Chunk(chunk_id, doc.doc_id, doc.title, sec_title, f"{header} {body}"))
                n += 1
    return chunks