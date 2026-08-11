"""Tests for the Ollama vision transcription boundary."""

import json
from typing import Any

from PIL import Image

import htr_tester.ollama_service as ollama_module
from htr_tester.ollama_service import OllamaTranscriptionService


class _FakeResponse:
    """Minimal context-managed HTTP response for the urllib client."""

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def read(self) -> bytes:
        return json.dumps(
            {"message": {"content": '"Viggiano, lì undici marzo"'}}
        ).encode("utf-8")


def test_ollama_request_sends_context_and_target_images(monkeypatch: Any) -> None:
    """The cloud draft receives region context and the exact target crop."""
    captured: dict[str, Any] = {}

    def fake_urlopen(request: Any, timeout: float) -> _FakeResponse:
        captured["url"] = request.full_url
        captured["payload"] = json.loads(request.data.decode("utf-8"))
        captured["timeout"] = timeout
        return _FakeResponse()

    monkeypatch.setattr(ollama_module, "urlopen", fake_urlopen)
    image = Image.new("RGB", (20, 10), "white")

    result = OllamaTranscriptionService().transcribe(
        line_image=image,
        region_image=image,
        model="gemma4:31b-cloud",
        base_url="http://localhost:11434/",
        existing_text="bad draft",
    )

    assert result == "Viggiano, lì undici marzo"
    assert captured["url"] == "http://localhost:11434/api/chat"
    assert captured["payload"]["model"] == "gemma4:31b-cloud"
    assert len(captured["payload"]["messages"][1]["images"]) == 2
