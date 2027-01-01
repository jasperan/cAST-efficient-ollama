import io
import json
import os
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import requests

from cast_ollama.chroma_db.wrapper import ChromaDBWrapper
from cast_ollama.cli import apply_overrides, build_parser, main
from cast_ollama.config import Config
from cast_ollama.demo import build_metadata_extractor, vectorize_code
from cast_ollama.embedding.embedder import CodeEmbedder
from cast_ollama.metadata.extractor import CodeMetadata, MuseGlimmerMetadataExtractor, OllamaMetadataExtractor

VALID_METADATA = {
    "purpose": "Add two numbers",
    "input_params": "a and b",
    "return_type": "number",
    "docstring": "Return the sum of a and b.",
    "dependencies": [],
    "complexity": "low",
}

ENV_KEYS = (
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


class FakeResponse:
    def __init__(self, payload, status_code=200):
        self.payload = payload
        self.status_code = status_code
        self.ok = status_code < 400

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        return self.payload


def chat_response(content=None, finish_reason="stop", reasoning_content="thinking..."):
    return {
        "choices": [
            {
                "message": {"role": "assistant", "content": content, "reasoning_content": reasoning_content},
                "finish_reason": finish_reason,
            }
        ]
    }


class TestMuseGlimmerExtractor(unittest.TestCase):
    @mock.patch("cast_ollama.metadata.extractor.requests.post")
    def test_extract_uses_openai_compatible_payload_and_parses_content(self, mock_post):
        mock_post.return_value = FakeResponse(chat_response(json.dumps(VALID_METADATA)))

        metadata = MuseGlimmerMetadataExtractor().extract("def add(a, b):\n    return a + b")

        self.assertIsInstance(metadata, CodeMetadata)
        self.assertEqual(metadata.purpose, "Add two numbers")
        self.assertEqual(metadata.complexity, "low")

        args, kwargs = mock_post.call_args
        self.assertEqual(args[0], "http://127.0.0.1:8020/v1/chat/completions")
        self.assertEqual(kwargs["timeout"], (10, 600))
        self.assertNotIn("headers", kwargs)
        payload = kwargs["json"]
        self.assertEqual(payload["model"], "muse-glimmer")
        self.assertEqual(payload["max_tokens"], 4096)
        self.assertEqual(payload["reasoning_effort"], "low")
        self.assertEqual(payload["response_format"]["type"], "json_schema")
        self.assertEqual(payload["response_format"]["json_schema"]["schema"], CodeMetadata.model_json_schema())
        for sampling_key in ("temperature", "top_p", "top_k"):
            self.assertNotIn(sampling_key, payload)

    @mock.patch("cast_ollama.metadata.extractor.requests.post")
    def test_retries_once_when_thinking_exhausts_max_tokens(self, mock_post):
        mock_post.side_effect = [
            FakeResponse(chat_response(content=None, finish_reason="length")),
            FakeResponse(chat_response(content=json.dumps(VALID_METADATA))),
        ]

        metadata = MuseGlimmerMetadataExtractor().extract("def add(a, b):\n    return a + b")

        self.assertEqual(metadata.purpose, "Add two numbers")
        budgets = [call.kwargs["json"]["max_tokens"] for call in mock_post.call_args_list]
        self.assertEqual(budgets, [4096, 8192])

    @mock.patch("cast_ollama.metadata.extractor.requests.post")
    def test_null_content_after_retry_gives_clear_fallback_not_reasoning(self, mock_post):
        reasoning_only = chat_response(content=None, finish_reason="length", reasoning_content=json.dumps(VALID_METADATA))
        mock_post.side_effect = [FakeResponse(reasoning_only), FakeResponse(reasoning_only)]

        metadata = MuseGlimmerMetadataExtractor().extract("def add(a, b):\n    return a + b")

        self.assertTrue(metadata.purpose.startswith("Unable to extract - "))
        self.assertIn("finish_reason='length'", metadata.purpose)
        self.assertIn("max_tokens=8192", metadata.purpose)
        self.assertNotEqual(metadata.purpose, "Add two numbers")
        self.assertEqual(mock_post.call_count, 2)

    @mock.patch("cast_ollama.metadata.extractor.requests.post")
    def test_no_retry_when_budget_cannot_grow_reports_clear_error(self, mock_post):
        class NoRetryExtractor(MuseGlimmerMetadataExtractor):
            def _retry_budget(self, used_tokens):
                return used_tokens

        mock_post.return_value = FakeResponse(chat_response(content=None, finish_reason="length"))

        metadata = NoRetryExtractor(max_tokens=16).extract("def add(a, b):\n    return a + b")

        self.assertEqual(mock_post.call_count, 1)
        self.assertIn("finish_reason='length'", metadata.purpose)
        self.assertIn("max_tokens=16", metadata.purpose)

    @mock.patch("cast_ollama.metadata.extractor.requests.post")
    def test_invalid_json_returns_clear_fallback(self, mock_post):
        mock_post.return_value = FakeResponse(chat_response(content="not json"))

        metadata = MuseGlimmerMetadataExtractor().extract("def add(a, b):\n    return a + b")

        self.assertIn("invalid metadata JSON", metadata.purpose)

    @mock.patch("cast_ollama.metadata.extractor.requests.post")
    def test_http_error_returns_clear_fallback(self, mock_post):
        mock_post.return_value = FakeResponse({}, status_code=500)

        metadata = MuseGlimmerMetadataExtractor().extract("def add(a, b):\n    return a + b")

        self.assertIn("Muse-Glimmer request failed", metadata.purpose)

    @mock.patch("cast_ollama.metadata.extractor.requests.post")
    def test_cache_avoids_second_request(self, mock_post):
        mock_post.return_value = FakeResponse(chat_response(content=json.dumps(VALID_METADATA)))
        extractor = MuseGlimmerMetadataExtractor()
        first = extractor.extract("def add(a, b):\n    return a + b")

        mock_post.side_effect = Exception("should not be called")
        second = extractor.extract("def add(a, b):\n    return a + b")

        self.assertEqual(first.purpose, second.purpose)
        self.assertEqual(mock_post.call_count, 1)


class _FakeMuseHandler(BaseHTTPRequestHandler):
    requests_seen = []

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        type(self).requests_seen.append({"path": self.path, "body": body, "headers": dict(self.headers)})
        payload = json.dumps(chat_response(content=json.dumps(VALID_METADATA))).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


class TestMuseGlimmerFakeServer(unittest.TestCase):
    def setUp(self):
        _FakeMuseHandler.requests_seen = []
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeMuseHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.endpoint = f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def test_extractor_talks_to_fake_server(self):
        metadata = MuseGlimmerMetadataExtractor(endpoint=self.endpoint).extract("def add(a, b):\n    return a + b")
        self.assertEqual(metadata.purpose, "Add two numbers")
        seen = _FakeMuseHandler.requests_seen[0]
        self.assertEqual(seen["path"], "/v1/chat/completions")
        self.assertEqual(seen["body"]["model"], "muse-glimmer")
        self.assertNotIn("Authorization", seen["headers"])

    def test_vectorize_enriches_chunks_with_muse_backend(self):
        previous = {
            "backend": Config.METADATA_BACKEND,
            "endpoint": Config.MUSE_GLIMMER_ENDPOINT,
            "model": Config.MUSE_GLIMMER_MODEL,
            "storage": Config.STORAGE_BACKEND,
            "chroma": Config.CHROMA_PERSIST_DIR,
        }
        with tempfile.TemporaryDirectory() as tmp:
            Config.METADATA_BACKEND = "muse-glimmer"
            Config.MUSE_GLIMMER_ENDPOINT = self.endpoint
            Config.MUSE_GLIMMER_MODEL = "muse-glimmer"
            Config.STORAGE_BACKEND = "chroma"
            Config.CHROMA_PERSIST_DIR = str(Path(tmp) / "chroma")
            ChromaDBWrapper._instance = None
            try:
                vectorize_code(
                    "def add(a, b):\n    return a + b\n",
                    file_path="add.py",
                    methods=["ast"],
                    embedder=CodeEmbedder(backend="hash"),
                    enrich_metadata=True,
                )
                stored = ChromaDBWrapper().get_collection().get(include=["metadatas"])
                self.assertEqual(stored["metadatas"][0]["purpose"], "Add two numbers")
            finally:
                ChromaDBWrapper._instance = None
                Config.METADATA_BACKEND = previous["backend"]
                Config.MUSE_GLIMMER_ENDPOINT = previous["endpoint"]
                Config.MUSE_GLIMMER_MODEL = previous["model"]
                Config.STORAGE_BACKEND = previous["storage"]
                Config.CHROMA_PERSIST_DIR = previous["chroma"]


class CleanConfigTestCase(unittest.TestCase):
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
        for key in ENV_KEYS:
            os.environ.pop(key, None)
        Config.reload()


class TestMuseGlimmerConfigAndCli(CleanConfigTestCase):
    def test_muse_defaults_are_ready_made_and_ollama_stays_default_backend(self):
        self.assertEqual(Config.METADATA_BACKEND, "ollama")
        self.assertEqual(Config.MUSE_GLIMMER_ENDPOINT, "http://127.0.0.1:8020/v1")
        self.assertEqual(Config.MUSE_GLIMMER_MODEL, "muse-glimmer")
        self.assertEqual(Config.MUSE_GLIMMER_TIMEOUT, 600)
        self.assertEqual(Config.MUSE_GLIMMER_MAX_TOKENS, 4096)
        self.assertEqual(Config.MUSE_GLIMMER_REASONING_EFFORT, "low")
        self.assertIsInstance(build_metadata_extractor(), OllamaMetadataExtractor)
        self.assertIsInstance(build_metadata_extractor("muse-glimmer"), MuseGlimmerMetadataExtractor)
        with self.assertRaises(ValueError):
            build_metadata_extractor("unknown")

    def test_cli_selects_muse_backend_and_overrides_endpoint_and_model(self):
        args = build_parser().parse_args(
            [
                "--action",
                "doctor",
                "--metadata-backend",
                "muse-glimmer",
                "--muse-endpoint",
                "http://127.0.0.1:9999/v1",
                "--muse-model",
                "custom-name",
            ]
        )
        apply_overrides(args)
        self.assertEqual(Config.METADATA_BACKEND, "muse-glimmer")
        self.assertEqual(Config.MUSE_GLIMMER_ENDPOINT, "http://127.0.0.1:9999/v1")
        self.assertEqual(Config.MUSE_GLIMMER_MODEL, "custom-name")

    def test_env_and_yaml_configure_muse(self):
        Path("config.yaml").write_text(
            "muse_glimmer:\n  endpoint: http://127.0.0.1:9000/v1\n  max_tokens: 8192\n", encoding="utf-8"
        )
        os.environ["MUSE_GLIMMER_MODEL"] = "env-model"
        Config.reload()
        self.assertEqual(Config.MUSE_GLIMMER_ENDPOINT, "http://127.0.0.1:9000/v1")
        self.assertEqual(Config.MUSE_GLIMMER_MAX_TOKENS, 8192)
        self.assertEqual(Config.MUSE_GLIMMER_MODEL, "env-model")

    def test_doctor_checks_muse_endpoint_when_selected(self):
        def fake_get(url, timeout=None):
            if url.endswith("/models"):
                return FakeResponse({"data": [{"id": "muse-glimmer"}]})
            raise requests.ConnectionError("ollama not running")

        stdout = io.StringIO()
        with mock.patch("cast_ollama.diagnostics.requests.get", side_effect=fake_get), mock.patch(
            "sys.argv",
            [
                "cast-ollama",
                "--action",
                "doctor",
                "--profile",
                "local",
                "--metadata-backend",
                "muse-glimmer",
            ],
        ), redirect_stdout(stdout):
            main()
        output = stdout.getvalue()
        self.assertIn("metadata backend: muse-glimmer", output)
        self.assertIn("muse endpoint:", output)
        self.assertIn("[reachable]", output)

        stdout = io.StringIO()
        with mock.patch("cast_ollama.diagnostics.requests.get", side_effect=fake_get), mock.patch(
            "sys.argv",
            [
                "cast-ollama",
                "--action",
                "doctor",
                "--profile",
                "local",
                "--metadata-backend",
                "muse-glimmer",
                "--output",
                "json",
            ],
        ), redirect_stdout(stdout):
            main()
        payload = json.loads(stdout.getvalue())
        self.assertEqual(payload["config"]["metadata_backend"], "muse-glimmer")
        self.assertEqual(payload["config"]["muse_glimmer_endpoint"], "http://127.0.0.1:8020/v1")
        self.assertEqual(payload["muse_glimmer_status"], "reachable")


if __name__ == "__main__":
    unittest.main()
