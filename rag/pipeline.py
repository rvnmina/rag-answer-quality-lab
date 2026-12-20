from __future__ import annotations
from dataclasses import asdict, dataclass
from pathlib import Path

from .corpus import chunk_docs, load_docs
from .generate import GENERATORS
from .retrieve import RETRIEVERS
from .text import configure


@dataclass(frozen=True)
class Config:
    retriever: str = "hybrid"
    chunk: int = 200
    k: int = 5
    symbols: bool = True
    stem: bool = True
    abstain: float = 0.4
    generator: str = "extractive"

    @property
    def overlap(self) -> int:
        return self.chunk // 4

    @property
    def name(self) -> str:
        tok = ("+sym" if self.symbols else "") + ("+stem" if self.stem else "")
        label = f"{self.retriever}-c{self.chunk}-k{self.k}{tok}-a{self.abstain:g}"
        if self.generator != "extractive":
            label += f"-{self.generator}"
        return label

    def as_dict(self) -> dict:
        return asdict(self)


class RAG:
    def __init__(self, docs_or_dir, cfg: Config = Config()):
        self.cfg = cfg
        if isinstance(docs_or_dir, (str, Path)):
            docs = load_docs(docs_or_dir)
        else:
            docs = docs_or_dir
        configure(cfg.symbols, cfg.stem)
        self.chunks = chunk_docs(docs, size=cfg.chunk, overlap=cfg.overlap)
        self.retriever = RETRIEVERS[cfg.retriever](self.chunks)
        if cfg.generator == "extractive":
            self.generator = GENERATORS["extractive"](self.chunks, abstain_below=cfg.abstain)
        else:
            self.generator = GENERATORS[cfg.generator](self.chunks)

    def retrieve(self, question: str):
        configure(self.cfg.symbols, self.cfg.stem)
        return self.retriever.search(question, self.cfg.k)

    def ask(self, question: str):
        hits = self.retrieve(question)
        answer = self.generator(question, hits)
        return answer, hits