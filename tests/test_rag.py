from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag import text
from rag.corpus import Doc, chunk_docs, clean_rst, load_docs, parse_header
from rag.faithfulness import LexicalJudge, split_cited, strip_citations
from rag.generate import ABSTAIN, ExtractiveGenerator
from rag.pipeline import RAG, Config
from rag.retrieve import BM25, Hybrid, HybridDense, TfIdf
from eval.run_eval import corrupt, has_keywords

CORPUS = ROOT / "data" / "corpus"


@pytest.fixture(autouse=True)
def reset_tokenizer():
    text.configure(False, False)
    yield
    text.configure(False, False)


@pytest.fixture(scope="module")
def rag():
    return RAG(str(CORPUS), Config())


def toy_docs():
    return [
        Doc("pep-0001", "Cats", {"PEP": "1"}, "PEP 1: Cats.\n\nCats purr when they are happy. Cats sleep a lot."),
        Doc("pep-0002", "Dogs", {"PEP": "2"}, "PEP 2: Dogs.\n\nDogs bark at the mailman. Dogs love walks."),
        Doc("pep-0003", "Birds", {"PEP": "3"}, "PEP 3: Birds.\n\nBirds sing at dawn. Penguins cannot fly."),
    ]


def test_tokenizer_switches():
    assert ":=" not in text.content_tokens("the := operator")
    assert ":=" in text.content_tokens("the := operator", symbols=True)
    assert text.content_tokens("naming names", stem=True) == ["name", "name"]
    assert text.critical_tokens("Use __matmul__ in 3.5 with CapWords") == {"matmul", "3.5", "capwords"}


def test_sentences_split_on_paragraphs_and_periods():
    got = text.sentences("First sentence here. Second sentence here.\n\nThird paragraph text.")
    assert got == ["First sentence here.", "Second sentence here.", "Third paragraph text."]


def test_parse_header_and_clean_rst():
    meta = parse_header("PEP: 8\nTitle: Style Guide\nAuthor: A,\n        B")
    assert meta["PEP"] == "8" and meta["Author"] == "A, B"
    assert clean_rst("See :pep:`617` and ``x = 1``.") == "See 617 and x = 1."


def test_corpus_has_27_peps_and_chunks_are_labelled():
    docs = load_docs(CORPUS)
    assert len(docs) == 27
    chunks = chunk_docs(docs, size=200, overlap=50)
    assert all(c.text.startswith("[PEP ") for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_chunk_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_docs(toy_docs(), size=10, overlap=10)


@pytest.mark.parametrize("cls", [BM25, TfIdf, Hybrid])
def test_retrievers_rank_the_obvious_document_first(cls):
    chunks = chunk_docs(toy_docs(), size=50, overlap=10)
    hits = cls(chunks).search("why do dogs bark", k=2)
    assert hits[0][0].doc_id == "pep-0002"


def test_hybrid_dense_with_a_fake_embedding_model():
    class FakeModel:
        model_name = "fake"

        def embed(self, texts):
            for t in texts:
                v = np.zeros(64)
                for w in t.lower().split():
                    v[sum(map(ord, w)) % 64] += 1
                yield v

    chunks = chunk_docs(toy_docs(), size=50, overlap=10)
    hits = HybridDense(chunks, model=FakeModel()).search("penguins fly", k=1)
    assert hits[0][0].doc_id == "pep-0003"


def test_extractive_generator_answers_and_abstains():
    chunks = chunk_docs(toy_docs(), size=50, overlap=10)
    gen = ExtractiveGenerator(chunks, abstain_below=0.5)
    hits = BM25(chunks).search("when do birds sing", k=2)
    ans = gen("when do birds sing", hits)
    assert not ans.abstained and "dawn" in ans.text and "[pep-0003#0]" in ans.text
    hits = BM25(chunks).search("quantum chromodynamics", k=2)
    assert gen("quantum chromodynamics", hits).text == ABSTAIN


def test_split_and_strip_citations():
    a = "Lines max 79. [pep-0008#8] Docs 72. [pep-0008#8] [pep-0008#9] trailing claim"
    assert split_cited(a) == [("Lines max 79.", ["pep-0008#8"]),
                              ("Docs 72.", ["pep-0008#8", "pep-0008#9"]),
                              ("trailing claim", [])]
    assert "pep-0008" not in strip_citations(a)


def test_lexical_judge_catches_each_kind_of_error():
    ctx = {"c#1": "[PEP 8: Style > Lines] Limit all lines to a maximum of 79 characters."}
    judge = LexicalJudge()
    assert judge.score("Limit all lines to a maximum of 79 characters. [c#1]", ctx)["faithfulness"] == 1.0
    assert judge.score("Limit all lines to a maximum of 99 characters. [c#1]", ctx)["faithfulness"] == 0.0
    assert judge.score("Do not limit lines to a maximum of 79 characters. [c#1]", ctx)["faithfulness"] == 0.0
    strict = LexicalJudge(min_precision=1.0)
    assert strict.score("Limit all lines to a maximum of 79 bytes. [c#1]", ctx)["faithfulness"] == 0.0
    assert judge.score("x [missing#9]", ctx)["invalid_citations"] == 1


def test_corrupt_changes_the_answer():
    ans = "PEP 8 (Style): Limit all lines to a maximum of 79 characters. [pep-0008#8]"
    rng = random.Random(0)
    bad = corrupt(ans, "number", rng, ["co_positions"])
    assert bad != ans and "79" not in bad.split("):")[1] and bad.endswith("[pep-0008#8]")
    assert "should not" in corrupt("PEP 8 (S): You should use spaces. [a#1]", "negation", rng, [])


def test_has_keywords_is_case_insensitive():
    assert has_keywords("Uses CAPWORDS", ["CapWords"]) and not has_keywords("nothing", ["x"])


def test_end_to_end_answers_known_questions(rag):
    ans, hits = rag.ask("What is the maximum line length recommended by PEP 8 for code?")
    assert "79" in strip_citations(ans.text) and hits[0][0].doc_id == "pep-0008"
    ans, _ = rag.ask("How do I configure Django's database connection pooling?")
    assert ans.abstained
