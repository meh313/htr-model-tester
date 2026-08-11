"""Ollama vision client for draft historical transcription suggestions."""

from __future__ import annotations

import base64
import io
import json
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from PIL import Image

from .pagexml_domain import VisionModelOption
from .transcription_prompt import SYSTEM_PROMPT, build_transcription_prompt


class OllamaTranscriptionService:
    """Generate a non-authoritative transcription from region and line images."""

    def list_models(
        self,
        *,
        base_url: str,
        timeout_seconds: float = 15.0,
    ) -> tuple[VisionModelOption, ...]:
        """Return models currently registered with the Ollama endpoint."""
        endpoint = f"{self._base_endpoint(base_url)}/api/tags"
        request = Request(endpoint, headers={"Accept": "application/json"}, method="GET")
        try:
            with urlopen(request, timeout=timeout_seconds) as response:
                decoded: Any = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Ollama returned HTTP {exc.code}: {detail}") from exc
        except URLError as exc:
            raise ConnectionError(f"Cannot reach Ollama at {endpoint}.") from exc
        if not isinstance(decoded, dict) or not isinstance(decoded.get("models"), list):
            raise RuntimeError("Ollama returned an unexpected model catalog.")
        models: list[VisionModelOption] = []
        for raw_model in decoded["models"]:
            if not isinstance(raw_model, dict):
                continue
            model_name = raw_model.get("name") or raw_model.get("model")
            if isinstance(model_name, str) and model_name.strip():
                normalized = model_name.strip()
                models.append(VisionModelOption(id=normalized, name=normalized))
        if not models:
            raise RuntimeError("Ollama has no available models.")
        return tuple(models)

    def transcribe(
        self,
        *,
        line_image: Image.Image,
        region_image: Image.Image,
        model: str,
        base_url: str,
        existing_text: str = "",
        timeout_seconds: float = 240.0,
    ) -> str:
        """Ask Ollama for exact diplomatic text and return only its draft."""
        normalized_model = model.strip()
        if not normalized_model:
            raise ValueError("An Ollama model name is required.")
        endpoint = self._endpoint(base_url)
        prompt = build_transcription_prompt(existing_text)
        payload = {
            "model": normalized_model,
            "stream": False,
            "messages": [
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": prompt,
                    "images": [
                        self._image_base64(region_image),
                        self._image_base64(line_image),
                    ],
                },
            ],
            "options": {"temperature": 0},
        }
        request = Request(
            endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=timeout_seconds) as response:
                decoded: Any = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Ollama returned HTTP {exc.code}: {detail}") from exc
        except URLError as exc:
            raise ConnectionError(
                f"Cannot reach Ollama at {endpoint}. Start/sign in to Ollama first."
            ) from exc
        if not isinstance(decoded, dict):
            raise RuntimeError("Ollama returned an unexpected response.")
        message = decoded.get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise RuntimeError("Ollama response contains no transcription text.")
        suggestion = self._clean_response(str(message["content"]))
        if not suggestion:
            raise RuntimeError("Ollama returned an empty transcription.")
        return suggestion

    @staticmethod
    def _endpoint(base_url: str) -> str:
        return f"{OllamaTranscriptionService._base_endpoint(base_url)}/api/chat"

    @staticmethod
    def _base_endpoint(base_url: str) -> str:
        """Validate and normalize an Ollama base URL."""
        normalized = base_url.strip().rstrip("/")
        parsed = urlparse(normalized)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("Ollama URL must begin with http:// or https://.")
        return normalized

    @staticmethod
    def _image_base64(image: Image.Image) -> str:
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="JPEG", quality=94)
        return base64.b64encode(buffer.getvalue()).decode("ascii")

    @staticmethod
    def _clean_response(value: str) -> str:
        stripped = value.strip()
        if stripped.startswith("```") and stripped.endswith("```"):
            lines = stripped.splitlines()
            stripped = "\n".join(lines[1:-1]).strip()
        if len(stripped) >= 2 and stripped[0] == stripped[-1] and stripped[0] in "\"'":
            stripped = stripped[1:-1].strip()
        return " ".join(stripped.splitlines()).strip()
