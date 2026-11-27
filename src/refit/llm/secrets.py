"""Secret scanning before any hosted LLM API call or logging (Safety Rule 6)."""

import re

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("nvidia_api_key", re.compile(r"nvapi-[A-Za-z0-9_-]{20,}")),
    ("openai_style_key", re.compile(r"sk-[A-Za-z0-9_-]{20,}")),
    ("groq_api_key", re.compile(r"gsk_[A-Za-z0-9]{20,}")),
    ("github_token", re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}")),
    ("aws_access_key", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("private_key_block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
)


class SecretLeakError(ValueError):
    """Raised when a secret or API key is detected in outbound LLM input."""


def scan_for_secrets(text: str) -> list[str]:
    """Return names of any secret patterns detected in text."""
    return [name for name, pattern in _SECRET_PATTERNS if pattern.search(text)]


def assert_no_secrets(text: str) -> None:
    """Raise SecretLeakError if any secret pattern is found in text."""
    hits = scan_for_secrets(text)
    if hits:
        raise SecretLeakError(f"Blocked outbound LLM payload containing secrets: {hits}")
