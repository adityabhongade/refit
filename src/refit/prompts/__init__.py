"""Versioned prompt templates and Safety Rule 3 data delimiters."""

from pathlib import Path

_PROMPTS_DIR = Path(__file__).resolve().parent


def load_prompt(name: str) -> tuple[str, str]:
    """Load prompt template by stem (e.g. 'planner_v1') and return (version, text)."""
    path = _PROMPTS_DIR / f"{name}.txt"
    if not path.exists():
        raise FileNotFoundError(f"Prompt template not found: {path}")
    return name, path.read_text(encoding="utf-8").strip()


def delimit_untrusted(label: str, content: str) -> str:
    """Wrap untrusted code/docs/comments in explicit data-only delimiters (Safety Rule 3)."""
    return f"<UNTRUSTED_DATA label={label!r}>\n{content}\n</UNTRUSTED_DATA>"
