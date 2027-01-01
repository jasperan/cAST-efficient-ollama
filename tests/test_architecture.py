"""Project invariants that automation can check, so agent instructions do not have to state them.

Every failure message says which rule broke and where to look.
"""
import ast
import inspect
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

import yaml

from cast_ollama.chroma_db import wrapper as chroma_wrapper
from cast_ollama.chunking import ast_chunker
from cast_ollama.chunking.ast_chunker import ASTChunker
from cast_ollama.cli import apply_overrides, build_parser
from cast_ollama.comparison.analyzer import Analyzer
from cast_ollama.config import AppConfig, Config
from cast_ollama.embedding.reranker import CodeReranker
from cast_ollama.oracle_db import operations as oracle_operations

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
PACKAGE = SRC / "cast_ollama"

CONFIG_ENV_KEYS = (
    "ORACLE_USER",
    "ORACLE_PASSWORD",
    "ORACLE_DSN",
    "OLLAMA_ENDPOINT",
    "OLLAMA_MODEL",
    "METADATA_BACKEND",
    "MUSE_GLIMMER_ENDPOINT",
    "MUSE_GLIMMER_MODEL",
    "MUSE_GLIMMER_TIMEOUT",
    "MUSE_GLIMMER_MAX_TOKENS",
    "MUSE_GLIMMER_REASONING_EFFORT",
    "EMBEDDING_BACKEND",
    "EMBEDDING_PROVIDER",
    "RERANKER_BACKEND",
    "RERANKER_PROVIDER",
    "STORAGE_BACKEND",
    "LOCAL_ONLY",
    "CHUNK_SIZE",
    "TOP_K_RERANK",
    "TOP_K_RETRIEVAL",
)


def non_whitespace(text: str) -> int:
    return len("".join(text.split()))


def imported_modules(path: Path) -> set:
    names = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), str(path))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module)
    return names


class TestEntryPoints(unittest.TestCase):
    def test_console_script_resolves_to_cli_main(self):
        pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        section = re.search(r"^\[project\.scripts\]\n(.*?)(?=^\[|\Z)", pyproject, re.M | re.S)
        self.assertIsNotNone(section, "pyproject.toml lost its [project.scripts] table")
        target = re.search(r'^cast-ollama\s*=\s*"([\w.]+):(\w+)"', section.group(1), re.M)
        self.assertIsNotNone(target, "the cast-ollama console script is not declared")

        module = __import__(target.group(1), fromlist=[target.group(2)])
        entry = getattr(module, target.group(2), None)
        from cast_ollama.cli import main

        self.assertIs(entry, main, "cast-ollama must run cast_ollama.cli:main")


class TestOptionalDependencyFallbacks(unittest.TestCase):
    """Every backend degrades to a local one instead of crashing when its optional dependency is absent."""

    BLOCKED = (
        "ollama",
        "oracledb",
        "sentence_transformers",
        "FlagEmbedding",
        "torch",
        "transformers",
        "tree_sitter",
        "tree_sitter_python",
    )

    SCRIPT = textwrap.dedent(
        """
        import importlib
        import importlib.abc
        import pkgutil
        import sys

        BLOCKED = {blocked!r}

        class Blocker(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path=None, target=None):
                if name.split(".")[0] in BLOCKED:
                    raise ModuleNotFoundError("blocked by the test: " + name, name=name)
                return None

        sys.meta_path.insert(0, Blocker())

        import cast_ollama

        for info in pkgutil.walk_packages(cast_ollama.__path__, "cast_ollama."):
            importlib.import_module(info.name)

        from cast_ollama.chunking.ast_chunker import ASTChunker
        from cast_ollama.embedding.embedder import CodeEmbedder
        from cast_ollama.embedding.reranker import CodeReranker
        from cast_ollama.metadata.extractor import OllamaMetadataExtractor
        from cast_ollama.oracle_db.operations import get_storage_backend

        chunker = ASTChunker(chunk_size=1000, overlap_percentage=0)
        assert chunker.backend == "python-ast", chunker.backend
        assert [c["symbol_name"] for c in chunker.chunk("def f():\\n    return 1\\n")] == ["f"]

        embedder = CodeEmbedder(backend="auto")
        embedder.embed("def f(): pass")
        assert embedder.active_provider == "local-hash", embedder.active_provider

        reranker = CodeReranker(provider="auto")
        assert reranker.rerank("f", ["def f(): pass"], 1)[0][0] == 0
        assert reranker.active_provider == "lexical", reranker.active_provider

        assert OllamaMetadataExtractor().extract("def f(): pass").complexity == "medium"
        assert get_storage_backend() == "chroma-persistent", get_storage_backend()
        print("fallbacks ok")
        """
    ).format(blocked=BLOCKED)

    def test_package_works_with_every_optional_dependency_missing(self):
        with tempfile.TemporaryDirectory() as workdir:
            env = {**os.environ, "PYTHONPATH": str(SRC), "PYTHONDONTWRITEBYTECODE": "1"}
            for key in CONFIG_ENV_KEYS:
                env.pop(key, None)
            proc = subprocess.run(
                [sys.executable, "-c", self.SCRIPT],
                cwd=workdir,
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
            )
        self.assertEqual(
            proc.returncode,
            0,
            "an optional dependency became mandatory (guard its import and keep the local fallback):\n"
            + proc.stderr[-2000:],
        )
        self.assertIn("fallbacks ok", proc.stdout)


class ConfigTestCase(unittest.TestCase):
    """Runs against a scratch working directory and a clean environment; restores the process-wide Config."""

    def setUp(self):
        self.addCleanup(Config.reload)
        workdir = tempfile.TemporaryDirectory()
        self.addCleanup(workdir.cleanup)
        previous_cwd = os.getcwd()
        self.addCleanup(os.chdir, previous_cwd)
        os.chdir(workdir.name)
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        for key in CONFIG_ENV_KEYS:
            os.environ.pop(key, None)
        Config.reload()

    def apply(self, *argv):
        args = build_parser().parse_args(["--action", "doctor", *argv])
        return apply_overrides(args)


class TestCliProfiles(ConfigTestCase):
    def test_local_profile_forces_local_backends(self):
        os.environ.update(EMBEDDING_BACKEND="auto", RERANKER_BACKEND="auto", STORAGE_BACKEND="oracle")
        Config.reload()

        embedding, reranker, enrich = self.apply()
        self.assertEqual((embedding, reranker, enrich), ("auto", "auto", False))
        self.assertEqual(Config.STORAGE_BACKEND, "oracle")
        self.assertFalse(Config.LOCAL_ONLY)

        embedding, reranker, enrich = self.apply("--profile", "local", "--storage-backend", "oracle")
        self.assertEqual((embedding, reranker, enrich), ("hash", "lexical", False))
        self.assertEqual(Config.STORAGE_BACKEND, "chroma", "--profile local must win over --storage-backend")
        self.assertTrue(Config.LOCAL_ONLY)


class TestConfigResolution(ConfigTestCase):
    def test_settings_resolve_cli_over_env_over_yaml_over_defaults(self):
        Path("config.yaml").write_text(
            "ollama:\n  model: yaml-model\napp:\n  chunk_size: 123\n  top_k_rerank: 7\n", encoding="utf-8"
        )
        os.environ["OLLAMA_MODEL"] = "env-model"
        os.environ["TOP_K_RERANK"] = "9"
        Config.reload()

        self.assertEqual(Config.CHUNK_SIZE, 123, "config.yaml must beat the built-in default")
        self.assertEqual(Config.OLLAMA_MODEL, "env-model", "an environment variable must beat config.yaml")
        self.assertEqual(Config.TOP_K_RERANK, 9, "an environment variable must beat config.yaml")
        self.assertEqual(Config.TOP_K_RETRIEVAL, AppConfig.DEFAULTS["app"]["top_k_retrieval"])

        self.apply("--ollama-model", "cli-model", "--db-user", "cli-user")
        self.assertEqual(Config.OLLAMA_MODEL, "cli-model", "a CLI flag must beat the environment")
        self.assertEqual(Config.ORACLE_USER, "cli-user")
        self.assertEqual(Config.CHUNK_SIZE, 123)

    def test_config_example_documents_every_default(self):
        example = yaml.safe_load((ROOT / "config.yaml.example").read_text(encoding="utf-8"))
        self.assertEqual(example, AppConfig.DEFAULTS, "config.yaml.example and AppConfig.DEFAULTS drifted apart")


class TestStorageFacade(unittest.TestCase):
    API = ("insert_chunk", "bulk_insert_chunks", "search_by_vector", "get_chunk_by_id", "delete_all_chunks")

    def test_chroma_wrapper_mirrors_the_oracle_operations_api(self):
        for name in self.API:
            expected = inspect.signature(getattr(oracle_operations, name)).parameters.values()
            actual = inspect.signature(getattr(chroma_wrapper, name)).parameters.values()
            self.assertEqual(
                [(p.name, p.default) for p in actual],
                [(p.name, p.default) for p in expected],
                f"chroma_db.wrapper.{name} must keep the signature of oracle_db.operations.{name}",
            )

    def test_storage_backends_are_reached_only_through_the_operations_facade(self):
        allowed = {
            "chromadb": {PACKAGE / "chroma_db" / "wrapper.py"},
            "oracledb": {PACKAGE / "oracle_db" / "connection.py"},
            "cast_ollama.chroma_db": {PACKAGE / "oracle_db" / "operations.py"},
        }
        offenders = []
        for path in sorted(PACKAGE.rglob("*.py")):
            if "chroma_db" in path.parts and path.name != "wrapper.py":
                continue
            for module in imported_modules(path):
                for restricted, owners in allowed.items():
                    if (module == restricted or module.startswith(restricted + ".")) and path not in owners:
                        offenders.append(f"{path.relative_to(ROOT)} imports {module}")
        self.assertEqual(
            offenders,
            [],
            "storage must be used through cast_ollama.oracle_db.operations, which owns the Oracle -> Chroma fallback",
        )


class TestAstChunkSizing(unittest.TestCase):
    """cAST limits chunks by non-whitespace characters and splits what does not fit into its children."""

    PADDED_CLASS = "class Padded:\n\n\n    def m(self):\n\n\n        return    1\n"
    TINY = "def tiny():\n    return 1\n"
    CLASS_AND_FUNCTION = (
        "class Big:\n"
        "    def first(self):\n"
        "        return 1\n"
        "\n"
        "    def second(self):\n"
        "        return 2\n"
        "\n"
        "\n"
        "def top():\n"
        "    return 3\n"
    )

    def chunkers(self, size):
        yield "tree-sitter", ASTChunker(chunk_size=size, overlap_percentage=0)
        with mock.patch.object(ast_chunker, "Parser", None):
            yield "python-ast", ASTChunker(chunk_size=size, overlap_percentage=0)

    def symbols(self, chunker, code):
        return [chunk["symbol_name"] for chunk in chunker.chunk(code)]

    def test_limit_counts_non_whitespace_characters_only(self):
        limit = non_whitespace(self.PADDED_CLASS)
        self.assertLess(limit, len(self.PADDED_CLASS))
        self.assertLessEqual(len(self.TINY), limit)
        for backend, chunker in self.chunkers(limit):
            with self.subTest(backend=backend):
                self.assertEqual(self.symbols(chunker, self.PADDED_CLASS + "\n" + self.TINY), ["Padded", "m", "tiny"])

    def test_oversized_class_is_split_into_its_methods_exactly_once(self):
        total = non_whitespace(self.CLASS_AND_FUNCTION.split("def top")[0])
        for backend, chunker in self.chunkers(total - 1):
            with self.subTest(backend=backend, fits=False):
                self.assertEqual(self.symbols(chunker, self.CLASS_AND_FUNCTION), ["first", "second", "top"])
        for backend, chunker in self.chunkers(total):
            with self.subTest(backend=backend, fits=True):
                chunks = chunker.chunk(self.CLASS_AND_FUNCTION)
                self.assertEqual([c["symbol_name"] for c in chunks], ["Big", "first", "second", "top"])
                self.assertIn("def second(self)", chunks[0]["content"])


class TestAnalyzerAndReranker(unittest.TestCase):
    def test_only_ast_results_are_reranked(self):
        class RecordingPipeline:
            def __init__(self):
                self.calls = []

            def search(self, **kwargs):
                self.calls.append(kwargs)
                return [{"chunk_id": "1", "chunk_content": "def f(): pass", "score": 0.5}]

        for use_rerank, expected in ((True, {"random": False, "ast": True}), (False, {"random": False, "ast": False})):
            pipeline = RecordingPipeline()
            Analyzer(search_pipeline=pipeline).analyze_query("q", methods=["random", "ast"], use_rerank=use_rerank)
            self.assertEqual({call["chunking_method"]: call["use_rerank"] for call in pipeline.calls}, expected)

    def test_reranker_returns_top_k_normalised_scores_best_first(self):
        candidates = [
            "def validate_email(address): return '@' in address",
            "print('hello')",
            "def validate(address): return True",
            "class Mailer: pass",
            "email = None",
        ]
        ranked = CodeReranker(provider="lexical").rerank("validate email address", candidates, top_k=3)
        self.assertEqual(len(ranked), 3)
        self.assertEqual(len({index for index, _ in ranked}), 3)
        scores = [score for _, score in ranked]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertTrue(all(0.0 <= score <= 1.0 for score in scores))


if __name__ == "__main__":
    unittest.main()
