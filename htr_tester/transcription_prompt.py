"""Shared diplomatic-transcription prompts for vision model providers."""

from __future__ import annotations

SYSTEM_PROMPT = (
    "Produce faithful archival transcriptions. Never invent characters that are "
    "not visible."
)


def build_transcription_prompt(existing_text: str = "") -> str:
    """Build the exact-line prompt, optionally including a Transkribus hint."""
    prompt = (
        "You are transcribing one handwritten line from a nineteenth-century "
        "Italian civil death register. The first image gives the surrounding "
        "region for context; the second image is the exact target line. "
        "Return only the exact diplomatic transcription of the target line. "
        "Preserve historical spelling, capitalization, accents, apostrophes, "
        "abbreviations, punctuation, and numbers. Do not translate, modernize, "
        "explain, guess missing text, or add quotation marks."
    )
    if existing_text.strip():
        prompt += (
            " Transkribus produced this unreliable draft; use it only as a "
            f"hint and correct it from the images: {existing_text.strip()!r}."
        )
    return prompt
