"""Multi-provider structured JSON LLM client (Gemini Interactions + OpenRouter/OpenAI/Ollama)."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from typing import Any

import requests

from auto_clipper.config import Settings

ProgressCallback = Callable[[str], None]

EXTRA_FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "gemini-3.1-flash-lite",
    "gemma-4-31b-it",
)

DEFAULT_PROVIDER_BASE_URLS: dict[str, str] = {
    "openrouter": "https://openrouter.ai/api/v1",
    "openai_compatible": "https://api.openai.com/v1",
    "ollama": "http://localhost:11434/v1",
}

DEFAULT_PROVIDER_MODELS: dict[str, str] = {
    "openrouter": "google/gemini-2.5-flash",
    "openai_compatible": "gpt-4o-mini",
    "ollama": "llama3.1",
}


def _notify(cb: ProgressCallback | None, message: str) -> None:
    if cb is not None:
        cb(message)


def is_transient_api_error(exc: Exception) -> bool:
    """Return True for temporary overload / rate-limit errors (503/429/unavailable)."""
    status_code = getattr(exc, "status_code", None)
    if status_code in {429, 500, 502, 503, 504}:
        return True
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "503",
            "429",
            "service_unavailable",
            "high demand",
            "resource_exhausted",
            "rate limit",
            "temporarily unavailable",
            "overloaded",
            "timed out",
            "timeout",
        )
    )


def strip_json_fences(raw_text: str) -> str:
    """Remove accidental markdown ```json fences or surrounding prose around a JSON object."""
    text = raw_text.strip()
    fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.DOTALL)
    if fence_match:
        return fence_match.group(1).strip()

    # Fallback: extract outermost JSON object when a third-party model adds preamble text
    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidate = text[first_brace : last_brace + 1].strip()
        try:
            json.loads(candidate)
            return candidate
        except json.JSONDecodeError:
            pass
    return text


def build_gemini_client(settings: Settings) -> Any:
    """Create a configured `google.genai.Client` for the Interactions API."""
    if not settings.gemini_api_key or settings.gemini_api_key == "your_gemini_api_key_here":
        raise ValueError(
            "GEMINI_API_KEY is not configured. Copy `.env.example` to `.env` and set your key."
        )
    try:
        from google import genai
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "google-genai is not installed. Run `pip install -e .[dev]` in your venv."
        ) from exc
    return genai.Client(
        api_key=settings.gemini_api_key,
        http_options={
            "timeout": 45_000,
            "retry_options": {"attempts": 1},
        },
    )


def create_gemini_interaction_with_fallback(
    genai_client: Any,
    *,
    primary_model: str,
    fallback_model: str,
    prompt: str,
    schema: dict[str, Any],
    system_instruction: str,
    retry_delay_seconds: float = 2.0,
    progress_callback: ProgressCallback | None = None,
) -> tuple[Any, str]:
    """Call Gemini Interactions API with fast-fail fallback (`(interaction, used_model)`)."""
    models_to_try: list[str] = [primary_model]
    if fallback_model:
        for candidate_model in (fallback_model, *EXTRA_FALLBACK_MODELS):
            if candidate_model and candidate_model not in models_to_try:
                models_to_try.append(candidate_model)

    last_error: Exception | None = None
    for model_idx, model_name in enumerate(models_to_try):
        has_next_model = model_idx + 1 < len(models_to_try)
        attempts_for_model = 1 if has_next_model else 2
        for attempt in range(1, attempts_for_model + 1):
            try:
                interaction = genai_client.interactions.create(
                    model=model_name,
                    system_instruction=system_instruction,
                    input=prompt,
                    response_format={
                        "type": "text",
                        "mime_type": "application/json",
                        "schema": schema,
                    },
                )
                return interaction, model_name
            except Exception as exc:
                last_error = exc
                if not is_transient_api_error(exc):
                    raise
                if attempt < attempts_for_model:
                    _notify(
                        progress_callback,
                        f"Model {model_name} sedang sibuk, mencoba ulang "
                        f"({attempt}/{attempts_for_model})...",
                    )
                    if retry_delay_seconds > 0:
                        time.sleep(retry_delay_seconds * attempt)
                    continue
                if has_next_model:
                    next_model = models_to_try[model_idx + 1]
                    _notify(
                        progress_callback,
                        f"Model {model_name} sedang padat (503/429), langsung beralih ke "
                        f"fallback {next_model}...",
                    )
                    break
                raise

    assert last_error is not None  # pragma: no cover
    raise last_error


def _call_openai_compatible(
    *,
    provider: str,
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    schema: dict[str, Any],
    system_instruction: str,
    timeout_seconds: float = 90.0,
) -> str:
    """Call an OpenRouter / OpenAI-compatible / Ollama `/chat/completions` endpoint."""
    resolved_base = (base_url or DEFAULT_PROVIDER_BASE_URLS.get(provider, "")).rstrip("/")
    if not resolved_base:
        raise ValueError(f"OPENAI_BASE_URL must be configured for provider '{provider}'.")

    resolved_model = model or DEFAULT_PROVIDER_MODELS.get(provider, "gpt-4o-mini")
    if provider != "ollama" and not api_key:
        raise ValueError(
            f"OPENAI_API_KEY is not configured for provider '{provider}'. "
            "Set it in `.env` or the sidebar."
        )

    endpoint = (
        resolved_base
        if resolved_base.endswith("/chat/completions")
        else f"{resolved_base}/chat/completions"
    )
    headers: dict[str, str] = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if provider == "openrouter":
        headers["HTTP-Referer"] = "https://github.com/tlr13/auto-clipper"
        headers["X-Title"] = "Auto Clipper"

    schema_hint = json.dumps(schema, ensure_ascii=False)
    full_system = (
        f"{system_instruction}\n\n"
        "Return ONLY a single valid JSON object matching this JSON Schema (no markdown fences, "
        f"no extra commentary):\n{schema_hint}"
    )

    payload: dict[str, Any] = {
        "model": resolved_model,
        "temperature": 0.3,
        "messages": [
            {"role": "system", "content": full_system},
            {"role": "user", "content": prompt},
        ],
        "response_format": {"type": "json_object"},
    }

    resp = requests.post(endpoint, headers=headers, json=payload, timeout=timeout_seconds)
    # Some local Ollama / custom servers reject `response_format`; retry cleanly without it
    if resp.status_code == 400 and "response_format" in resp.text.lower():
        payload.pop("response_format", None)
        resp = requests.post(endpoint, headers=headers, json=payload, timeout=timeout_seconds)

    if resp.status_code >= 400:
        raise RuntimeError(
            f"LLM provider '{provider}' returned HTTP {resp.status_code}: {resp.text[:300]}"
        )

    body = resp.json()
    choices = body.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    content = message.get("content") or ""
    if isinstance(content, list):
        return "".join(
            str(part.get("text", "")) for part in content if isinstance(part, dict)
        ).strip()
    return str(content).strip()


def generate_structured_json(
    *,
    settings: Settings,
    prompt: str,
    schema: dict[str, Any],
    system_instruction: str,
    active_model: str | None = None,
    client: Any | None = None,
    retry_delay_seconds: float = 2.0,
    progress_callback: ProgressCallback | None = None,
) -> tuple[str, str]:
    """Generate structured JSON via the configured LLM provider.

    Returns `(clean_json_text, used_model_name)`.
    When `client` is passed directly, always uses that Gemini Interactions client (for DI/tests).
    """
    provider = "gemini" if client is not None else settings.llm_provider

    if provider == "gemini":
        genai_client = client if client is not None else build_gemini_client(settings)
        primary = active_model or settings.gemini_model
        interaction, used_model = create_gemini_interaction_with_fallback(
            genai_client,
            primary_model=primary,
            fallback_model=settings.gemini_fallback_model,
            prompt=prompt,
            schema=schema,
            system_instruction=system_instruction,
            retry_delay_seconds=retry_delay_seconds,
            progress_callback=progress_callback,
        )
        raw_output = getattr(interaction, "output_text", None) or ""
        return strip_json_fences(raw_output), used_model

    model_name = (
        active_model
        or settings.openai_model
        or DEFAULT_PROVIDER_MODELS.get(provider, "gpt-4o-mini")
    )
    raw_output = _call_openai_compatible(
        provider=provider,
        base_url=settings.openai_base_url,
        api_key=settings.openai_api_key,
        model=model_name,
        prompt=prompt,
        schema=schema,
        system_instruction=system_instruction,
    )
    return strip_json_fences(raw_output), model_name
