from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from rag.pipeline import RAG, Config  # noqa: E402
from rag.retrieve import RETRIEVERS  # noqa: E402


def show(rag: RAG, question: str, show_context: bool) -> None:
    answer, hits = rag.ask(question)
    print(f"\nQ: {question}")
    print(f"A: {answer.text}")
    cov = answer.debug.get("coverage")
    if cov is not None:
        print(f"   (evidence coverage {cov:.2f}, abstain threshold {rag.cfg.abstain})")
    print("Retrieved:")
    for i, (chunk, score) in enumerate(hits, 1):
        print(f"  {i}. {chunk.chunk_id:14s} score={score:.3f}  {chunk.title} > {chunk.section}")
        if show_context:
            print("     " + chunk.text[:600].replace("\n", " ") + ("..." if len(chunk.text) > 600 else ""))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Ask questions about the PEP corpus.")
    ap.add_argument("question", nargs="*", help="the question (omit for interactive mode)")
    ap.add_argument("--corpus", default=str(ROOT / "data" / "corpus"))
    ap.add_argument("--retriever", default=Config.retriever, choices=list(RETRIEVERS))
    ap.add_argument("--k", type=int, default=Config.k)
    ap.add_argument("--abstain", type=float, default=Config.abstain)
    ap.add_argument("--generator", default=Config.generator, choices=["extractive"])
    ap.add_argument("--show-context", action="store_true", help="print the retrieved chunk text")
    args = ap.parse_args(argv)

    cfg = Config(retriever=args.retriever, k=args.k, abstain=args.abstain, generator=args.generator)
    print(f"Building index ({cfg.name}) ...", flush=True)
    rag = RAG(args.corpus, cfg)
    print(f"Indexed {len(rag.chunks)} chunks.")

    if args.question:
        show(rag, " ".join(args.question), args.show_context)
        return 0
    print("Interactive mode. Type a question; press Enter on an empty line to quit.")
    while True:
        try:
            question = input("\n> ").strip()
        except EOFError:
            break
        if not question:
            break
        show(rag, question, args.show_context)
    return 0


if __name__ == "__main__":
    sys.exit(main())
