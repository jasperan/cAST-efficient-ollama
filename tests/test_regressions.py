import tempfile
import unittest
from pathlib import Path

from cast_ollama.chroma_db import wrapper as chroma
from cast_ollama.chroma_db.wrapper import ChromaDBWrapper
from cast_ollama.chunking.ast_chunker import ASTChunker
from cast_ollama.chunking.random_chunker import RandomChunker
from cast_ollama.config import Config
from cast_ollama.demo import vectorize_code
from cast_ollama.embedding.embedder import CodeEmbedder
from cast_ollama.embedding.reranker import _FlagEmbeddingBackend


class TestChunkerRegressions(unittest.TestCase):
    def test_ast_chunks_with_non_ascii_source_are_not_shifted(self):
        code = '# héllo ñ ü ü ü\ndef foo():\n    return "é"\n\ndef bar():\n    return 2\n'
        chunker = ASTChunker(chunk_size=1000, overlap_percentage=0)
        by_name = {c["function_name"]: c["content"] for c in chunker.chunk(code)}
        self.assertEqual(by_name["foo"], 'def foo():\n    return "é"')
        self.assertEqual(by_name["bar"], "def bar():\n    return 2")

    def test_ast_overlap_does_not_compound(self):
        code = "\n".join(f"def f{i}():\n    return {i}\n" for i in range(6))
        chunks = ASTChunker(chunk_size=1000, overlap_percentage=50).chunk(code)
        for chunk in chunks[1:]:
            # each function is 2 lines; 50% overlap is 1 line, so at most one extra line
            self.assertLessEqual(chunk["content"].count("\n"), 2)

    def test_random_chunker_line_numbers_match_text(self):
        code = "\n".join(f"line{i}" for i in range(20))
        lines = code.split("\n")
        for chunk in RandomChunker(chunk_size=30, overlap_percentage=50).chunk(code):
            expected = "\n".join(lines[chunk["start_line"] - 1 : chunk["end_line"]])
            self.assertIn(chunk["content"].rstrip("\n"), expected)
            self.assertLessEqual(chunk["end_line"], len(lines))
            self.assertEqual(code[chunk["char_start"] : chunk["char_end"]], chunk["content"])

    def test_random_chunker_rejects_non_advancing_overlap(self):
        with self.assertRaises(ValueError):
            RandomChunker(chunk_size=10, overlap_percentage=100).chunk("x" * 50)


class _FakeFlag:
    def compute_score(self, pairs, normalize=True):
        return 0.7 if len(pairs) == 1 else [0.1] * len(pairs)


class TestRerankerRegression(unittest.TestCase):
    def test_flag_backend_single_candidate(self):
        backend = _FlagEmbeddingBackend.__new__(_FlagEmbeddingBackend)
        backend.reranker = _FakeFlag()
        self.assertEqual(backend.rerank("q", ["only"], 3), [(0, 0.7)])


class TestAppendRegression(unittest.TestCase):
    def test_append_keeps_existing_chunks(self):
        previous = Config.CHROMA_PERSIST_DIR
        with tempfile.TemporaryDirectory() as tmp:
            Config.CHROMA_PERSIST_DIR = str(Path(tmp) / "chroma")
            Config.STORAGE_BACKEND = "chroma"
            ChromaDBWrapper._instance = None
            try:
                embedder = CodeEmbedder(backend="hash")
                code = "def a():\n    return 1\n"
                vectorize_code(code, file_path="a.py", methods=["ast"], embedder=embedder)
                n1 = ChromaDBWrapper().get_collection().count()
                vectorize_code(code, file_path="b.py", methods=["ast"], embedder=embedder, append=True)
                self.assertEqual(ChromaDBWrapper().get_collection().count(), n1 * 2)
                vectorize_code(code, file_path="c.py", methods=["ast"], embedder=embedder)
                self.assertEqual(ChromaDBWrapper().get_collection().count(), n1)
            finally:
                ChromaDBWrapper._instance = None
                Config.CHROMA_PERSIST_DIR = previous


if __name__ == "__main__":
    unittest.main()
