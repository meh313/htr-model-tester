"""OpenRouter vision client and searchable model catalog."""

from __future__ import annotations

import base64
import io
import json
import os
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from PIL import Image

from .pagexml_domain import VisionModelOption
from .transcription_prompt import SYSTEM_PROMPT, build_transcription_prompt

_CHAT_ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
_MODELS_ENDPOINT = "https://openrouter.ai/api/v1/models"


class OpenRouterTranscriptionService:
    """List OpenRouter vision models and request exact-line transcriptions."""

    def list_vision_models(
        self,
        *,
        timeout_seconds: float = 30.0,
    ) -> tuple[VisionModelOption, ...]:
        """Return models that accept images and produce text."""
        query = urlencode(
            {
                "input_modalities": "image",
                "output_modalities": "text",
                "sort": "most-popular",
            }
        )
        request = Request(
            f"{_MODELS_ENDPOINT}?{query}",
            headers={"Accept": "application/json"},
            method="GET",
        )
        decoded = self._send_json(request, timeout_seconds)
        raw_models = decoded.get("data")
        if not isinstance(raw_models, list):
            raise RuntimeError("OpenRouter returned no model catalog.")
        models: list[VisionModelOption] = []
        for raw_model in raw_models:
            if not isinstance(raw_model, dict):
                continue
            model_id = raw_model.get("id")
            name = raw_model.get("name")
            architecture = raw_model.get("architecture")
            if not isinstance(model_id, str) or not model_id.strip():
                continue
            if not self._supports_vision_text(architecture):
                continue
            models.append(
                VisionModelOption(
                    id=model_id.strip(),
                    name=str(name).strip() if name else model_id.strip(),
                )
            )
        if not models:
            raise RuntimeError("OpenRouter returned no vision-to-text models.")
        return tuple(models)

    def transcribe(
        self,
        *,
        line_image: Image.Image,
        region_image: Image.Image,
        model: str,
        api_key: str,
        existing_text: str = "",
        timeout_seconds: float = 240.0,
    ) -> str:
        """Request one diplomatic transcription from OpenRouter."""
        normalized_model = model.strip()
        if not normalized_model:
            raise ValueError("An OpenRouter model is required.")
        normalized_key = api_key.strip() or os.environ.get(
            "OPENROUTER_API_KEY", ""
        ).strip()
        if not normalized_key:
            raise ValueError(
                "Enter an OpenRouter API key or set OPENROUTER_API_KEY in WSL."
            )
        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": build_transcription_prompt(existing_text),
            },
            self._image_content(region_image),
            self._image_content(line_image),
        ]
        payload = {
            "model": normalized_model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": content},
            ],
            "temperature": 0,
        }
        request = Request(
            _CHAT_ENDPOINT,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {normalized_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        decoded = self._send_json(request, timeout_seconds)
        choices = decoded.get("choices")
        if not isinstance(choices, list) or not choices:
            raise RuntimeError("OpenRouter response contains no transcription.")
        first_choice = choices[0]
        if not isinstance(first_choice, dict):
            raise RuntimeError("OpenRouter returned an unexpected response.")
        message = first_choice.get("message")
        if not isinstance(message, dict) or not isinstance(
            message.get("content"), str
        ):
            raise RuntimeError("OpenRouter response contains no transcription text.")
        suggestion = self._clean_response(str(message["content"]))
        if not suggestion:
            raise RuntimeError("OpenRouter returned an empty transcription.")
        return suggestion

    @staticmethod
    def _supports_vision_text(architecture: object) -> bool:
        """Validate catalog modalities even when server-side filters drift."""
        if not isinstance(architecture, dict):
            return False
        inputs = architecture.get("input_modalities")
        outputs = architecture.get("output_modalities")
        return (
            isinstance(inputs, list)
            and "image" in inputs
            and isinstance(outputs, list)
            and "text" in outputs
        )

    @classmethod
    def _image_content(cls, image: Image.Image) -> dict[str, Any]:
        """Encode a private local crop as an OpenRouter image data URL."""
        return {
            "type": "image_url",
            "image_url": {
                "url": f"data:image/jpeg;base64,{cls._image_base64(image)}"
            },
        }

    @staticmethod
    def _image_base64(image: Image.Image) -> str:
        """Encode an RGB JPEG without writing a temporary image file."""
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="JPEG", quality=94)
        return base64.b64encode(buffer.getvalue()).decode("ascii")

    @staticmethod
    def _send_json(request: Request, timeout_seconds: float) -> dict[str, Any]:
        """Send one request and normalize network/API errors."""
        try:
            with urlopen(request, timeout=timeout_seconds) as response:
                decoded: Any = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"OpenRouter returned HTTP {exc.code}: {detail}"
            ) from exc
        except URLError as exc:
            raise ConnectionError("Cannot reach OpenRouter.") from exc
        if not isinstance(decoded, dict):
            raise RuntimeError("OpenRouter returned an unexpected response.")
        return decoded

    @staticmethod
    def _clean_response(value: str) -> str:
        """Remove common model wrappers without changing the transcription."""
        stripped = value.strip()
        if stripped.startswith("```") and stripped.endswith("```"):
            lines = stripped.splitlines()
            stripped = "\n".join(lines[1:-1]).strip()
        if len(stripped) >= 2 and stripped[0] == stripped[-1] and stripped[0] in "\"'":
            stripped = stripped[1:-1].strip()
        return " ".join(stripped.splitlines()).strip()
