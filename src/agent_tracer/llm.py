"""LLM provider abstraction.

Offline-first: by default this uses :class:`MockLLM`, a deterministic, network-free
provider so tests and CI are reproducible and green without any API key. Set
``LLM_PROVIDER=anthropic`` (plus ``ANTHROPIC_API_KEY``) to route calls to real Claude.

The mock also exposes a deterministic token estimate (:func:`estimate_tokens`) so a
traced mock agent run produces stable, assertable token and cost numbers.
"""

from __future__ import annotations

import hashlib
import os
import re
from typing import Protocol

DEFAULT_ANTHROPIC_MODEL = "claude-opus-4-8"

_WORD_RE = re.compile(r"\S+")


def estimate_tokens(text: str) -> int:
    """Deterministic, offline token estimate for a prompt or completion.

    Counts whitespace-delimited words — a crude but stable proxy for tokens that
    depends only on the input text, so a mock trace yields reproducible totals.
    Always returns at least 1 for non-empty input.
    """
    n = len(_WORD_RE.findall(text))
    return max(1, n) if text.strip() else 0


class LLM(Protocol):
    """Minimal completion interface every provider implements."""

    def complete(self, prompt: str, **kwargs) -> str:  # pragma: no cover - protocol
        ...


class MockLLM:
    """Deterministic, offline model stand-in.

    The completion is a pure function of the prompt (a short hash-tagged string),
    and :meth:`complete_with_usage` also reports a deterministic token count derived
    from the prompt and response lengths — enough to drive a realistic, reproducible
    traced agent run without any network or API key.
    """

    def complete(self, prompt: str, **kwargs) -> str:
        digest = hashlib.sha256(prompt.encode()).hexdigest()[:8]
        return f"[mock-response {digest}]"

    def complete_with_usage(self, prompt: str, **kwargs) -> tuple[str, int]:
        """Return ``(response, tokens)`` where tokens = prompt + response estimate."""
        response = self.complete(prompt, **kwargs)
        tokens = estimate_tokens(prompt) + estimate_tokens(response)
        return response, tokens


class AnthropicLLM:
    """Real Claude provider. The SDK is imported lazily so it stays optional."""

    def __init__(self, model: str | None = None, api_key: str | None = None) -> None:
        self.model = model or os.environ.get("ANTHROPIC_MODEL", DEFAULT_ANTHROPIC_MODEL)
        self._api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not self._api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is required for the anthropic provider.")

    def complete(self, prompt: str, **kwargs) -> str:
        import anthropic  # lazy: only needed when actually calling a real model

        client = anthropic.Anthropic(api_key=self._api_key)
        msg = client.messages.create(
            model=self.model,
            max_tokens=kwargs.get("max_tokens", 512),
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(block.text for block in msg.content if block.type == "text")


def get_llm(provider: str | None = None) -> LLM:
    """Return the configured provider. Defaults to the offline MockLLM."""
    provider = provider or os.environ.get("LLM_PROVIDER", "mock")
    if provider == "anthropic":
        return AnthropicLLM()
    if provider == "mock":
        return MockLLM()
    raise ValueError(f"Unknown LLM provider: {provider!r}")
