"""Tests for OpenRouter vision discovery and transcription requests."""

import json
from typing import Any

from PIL import Image

import htr_tester.openrouter_service as openrouter_module
from htr_tester.openrouter_service import OpenRouterTranscriptionService


class _FakeResponse:
    """Context-managed JSON response used by the urllib boundary."""

    def __init__(self, payload: dict[str, Any]) -> None:
        """Store one serializable API payload."""
        self._payload = payload

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def read(self) -> bytes:
        """Return the configured response as UTF-8 JSON."""
        return json.dumps(self._payload).encode("utf-8")


def test_openrouter_catalog_keeps_only_image_to_text_models(
    monkeypatch: Any,
) -> None:
    """The searchable catalog excludes incompatible text-only models."""
    payload = {
        "data": [
            {
                "id": "provider/vision-model",
                "name": "Vision Model",
                "architecture": {
                    "input_modalities": ["text", "image"],
                    "output_modalities": ["text"],
                },
            },
            {
                "id": "provider/text-model",
                "name": "Text Model",
                "architecture": {
                    "input_modalities": ["text"],
                    "output_modalities": ["text"],
                },
            },
        ]
    }

    def fake_urlopen(request: Any, timeout: float) -> _FakeResponse:
        assert "input_modalities=image" in request.full_url
        assert timeout == 30.0
        return _FakeResponse(payload)

    monkeypatch.setattr(openrouter_module, "urlopen", fake_urlopen)

    models = OpenRouterTranscriptionService().list_vision_models()

    assert [(model.id, model.name) for model in models] == [
        ("provider/vision-model", "Vision Model")
    ]


def test_openrouter_transcription_sends_two_private_image_data_urls(
    monkeypatch: Any,
) -> None:
    """OpenRouter receives context then target crop with bearer authentication."""
    captured: dict[str, Any] = {}

    def fake_urlopen(request: Any, timeout: float) -> _FakeResponse:
        captured["url"] = request.full_url
        captured["headers"] = dict(request.header_items())
        captured["payload"] = json.loads(request.data.decode("utf-8"))
        captured["timeout"] = timeout
        return _FakeResponse(
            {"choices": [{"message": {"content": '"Atto numero tre"'}}]}
        )

    monkeypatch.setattr(openrouter_module, "urlopen", fake_urlopen)
    image = Image.new("RGB", (20, 10), "white")

    result = OpenRouterTranscriptionService().transcribe(
        line_image=image,
        region_image=image,
        model="provider/vision-model",
        api_key="secret-test-key",
        existing_text="bad draft",
    )

    content = captured["payload"]["messages"][1]["content"]
    assert result == "Atto numero tre"
    assert captured["url"].endswith("/api/v1/chat/completions")
    assert captured["headers"]["Authorization"] == "Bearer secret-test-key"
    assert [item["type"] for item in content] == [
        "text",
        "image_url",
        "image_url",
    ]
    assert content[1]["image_url"]["url"].startswith(
        "data:image/jpeg;base64,"
    )
