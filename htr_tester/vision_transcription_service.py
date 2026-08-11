"""Provider router for PAGE XML vision transcription requests."""

from __future__ import annotations

from PIL import Image

from .ollama_service import OllamaTranscriptionService
from .openrouter_service import OpenRouterTranscriptionService


class VisionTranscriptionService:
    """Route one transcription request to Ollama or OpenRouter."""

    def __init__(
        self,
        ollama: OllamaTranscriptionService,
        openrouter: OpenRouterTranscriptionService,
    ) -> None:
        """Store provider-specific clients."""
        self._ollama = ollama
        self._openrouter = openrouter

    def transcribe(
        self,
        *,
        line_image: Image.Image,
        region_image: Image.Image,
        provider: str,
        model: str,
        base_url: str,
        api_key: str,
        existing_text: str = "",
        timeout_seconds: float = 240.0,
    ) -> str:
        """Dispatch the request to the explicitly selected provider."""
        normalized_provider = provider.strip().lower()
        if normalized_provider == "ollama":
            return self._ollama.transcribe(
                line_image=line_image,
                region_image=region_image,
                model=model,
                base_url=base_url,
                existing_text=existing_text,
                timeout_seconds=timeout_seconds,
            )
        if normalized_provider == "openrouter":
            return self._openrouter.transcribe(
                line_image=line_image,
                region_image=region_image,
                model=model,
                api_key=api_key,
                existing_text=existing_text,
                timeout_seconds=timeout_seconds,
            )
        raise ValueError(f"Unsupported transcription provider: {provider!r}")
