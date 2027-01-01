from __future__ import annotations

import hashlib
import logging
from typing import List, Optional

import requests
from pydantic import BaseModel, ValidationError

from cast_ollama.config import Config

try:
    from ollama import chat
except Exception as exc:  # pragma: no cover - depends on optional runtime package
    chat = None
    OLLAMA_IMPORT_ERROR = exc
else:
    OLLAMA_IMPORT_ERROR = None

logger = logging.getLogger(__name__)


class CodeMetadata(BaseModel):
    purpose: str
    input_params: str
    return_type: str
    docstring: Optional[str]
    dependencies: List[str]
    complexity: str


def build_metadata_prompt(code_chunk: str) -> str:
    return f"""
        Analyze this Python code and extract metadata in JSON format.

        Code:
        {code_chunk}

        Extract:
        1. purpose: One-line description of what this code does
        2. input_params: Description of input parameters
        3. return_type: What this function/class returns
        4. docstring: A clean docstring (optional)
        5. dependencies: List of imported modules or called functions
        6. complexity: 'low', 'medium', or 'high' based on code complexity

        Return only valid JSON matching the schema.
        """


class OllamaMetadataExtractor:
    def __init__(self, endpoint: str = Config.OLLAMA_ENDPOINT, model: str = Config.OLLAMA_MODEL):
        self.endpoint = endpoint
        self.model = model
        self.cache = {}

    def extract(self, code_chunk: str) -> CodeMetadata:
        chunk_hash = hashlib.sha256(code_chunk.encode()).hexdigest()
        if chunk_hash in self.cache:
            return self.cache[chunk_hash]

        prompt = build_metadata_prompt(code_chunk)

        try:
            if chat is None:
                raise RuntimeError(f"ollama package unavailable: {OLLAMA_IMPORT_ERROR}")

            response = chat(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                format=CodeMetadata.model_json_schema(),
                stream=False,
                options={"temperature": 0.0},
            )

            metadata = CodeMetadata.model_validate_json(response["message"]["content"])
            self.cache[chunk_hash] = metadata
            logger.info("Metadata extracted successfully.")
            return metadata
        except Exception as exc:
            logger.error("Error extracting metadata: %s", exc)
            return CodeMetadata(
                purpose="Unable to extract - check Ollama connection",
                input_params="",
                return_type="unknown",
                docstring=None,
                dependencies=[],
                complexity="medium",
            )


class MuseGlimmerMetadataExtractor:
    """Extract code metadata from a Muse-Glimmer server through its OpenAI-compatible chat endpoint."""

    def __init__(
        self,
        endpoint: Optional[str] = None,
        model: Optional[str] = None,
        timeout: Optional[float] = None,
        max_tokens: Optional[int] = None,
        reasoning_effort: Optional[str] = None,
    ):
        self.endpoint = endpoint or Config.MUSE_GLIMMER_ENDPOINT
        self.model = model or Config.MUSE_GLIMMER_MODEL
        self.timeout = float(Config.MUSE_GLIMMER_TIMEOUT if timeout is None else timeout)
        self.max_tokens = int(Config.MUSE_GLIMMER_MAX_TOKENS if max_tokens is None else max_tokens)
        self.reasoning_effort = reasoning_effort or Config.MUSE_GLIMMER_REASONING_EFFORT
        self.cache = {}

    def _request(self, prompt: str, max_tokens: int) -> dict:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "reasoning_effort": self.reasoning_effort,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "CodeMetadata", "schema": CodeMetadata.model_json_schema()},
            },
        }
        try:
            response = requests.post(
                f"{self.endpoint.rstrip('/')}/chat/completions",
                json=payload,
                timeout=(10, self.timeout),
            )
            response.raise_for_status()
            return response.json()
        except requests.RequestException as exc:
            raise RuntimeError(f"Muse-Glimmer request failed: {exc}") from exc
        except ValueError as exc:
            raise RuntimeError("Muse-Glimmer returned a non-JSON response") from exc

    def _retry_budget(self, used_tokens: int) -> int:
        return max(used_tokens * 2, 8192)

    @staticmethod
    def _answer(data: dict) -> tuple[Optional[str], Optional[str]]:
        choices = data.get("choices") or []
        choice = choices[0] if choices else {}
        message = choice.get("message") or {}
        content = message.get("content")
        if content is not None and not isinstance(content, str):
            content = None
        return content, choice.get("finish_reason")

    def extract(self, code_chunk: str) -> CodeMetadata:
        chunk_hash = hashlib.sha256(code_chunk.encode()).hexdigest()
        if chunk_hash in self.cache:
            return self.cache[chunk_hash]

        prompt = build_metadata_prompt(code_chunk)
        try:
            used_tokens = self.max_tokens
            data = self._request(prompt, used_tokens)
            content, finish_reason = self._answer(data)
            if finish_reason == "length":
                retry_tokens = self._retry_budget(used_tokens)
                if retry_tokens > used_tokens:
                    logger.warning(
                        "Muse-Glimmer stopped at max_tokens=%s (finish_reason=length); retrying with max_tokens=%s",
                        used_tokens,
                        retry_tokens,
                    )
                    used_tokens = retry_tokens
                    data = self._request(prompt, used_tokens)
                    content, finish_reason = self._answer(data)
            if not content or not content.strip():
                raise RuntimeError(
                    f"Muse-Glimmer returned no answer (finish_reason={finish_reason!r}, max_tokens={used_tokens})"
                )
            try:
                metadata = CodeMetadata.model_validate_json(content)
            except ValidationError as exc:
                raise RuntimeError(f"Muse-Glimmer returned invalid metadata JSON: {exc.errors()[0]['msg']}") from exc
            self.cache[chunk_hash] = metadata
            logger.info("Metadata extracted successfully.")
            return metadata
        except Exception as exc:
            logger.error("Error extracting metadata: %s", exc)
            return CodeMetadata(
                purpose=f"Unable to extract - {exc}",
                input_params="",
                return_type="unknown",
                docstring=None,
                dependencies=[],
                complexity="medium",
            )
