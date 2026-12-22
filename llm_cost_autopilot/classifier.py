"""Heuristic request complexity classification.

The classifier scores a prompt from observable signals only: length,
code / maths / reasoning keywords, numeric density, and multi-part
structure. It deliberately favours cheap, explainable rules over a model
call, because the point of routing is to avoid paying premium prices for
work that does not need them. Every score carries its reasons so routing
decisions can be audited.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum


class Complexity(str, Enum):
    SIMPLE = "simple"
    MODERATE = "moderate"
    COMPLEX = "complex"


CODE_KEYWORDS = frozenset(
    {
        "algorithm", "api", "bug", "class", "code", "compile", "debug",
        "function", "implement", "javascript", "python", "refactor",
        "regex", "script", "sql", "stack", "typescript",
    }
)

MATH_KEYWORDS = frozenset(
    {
        "calculate", "derivative", "equation", "integral", "matrix",
        "percentage", "probability", "prove", "theorem", "variance",
    }
)

REASONING_KEYWORDS = frozenset(
    {
        "analyse", "analyze", "compare", "critique", "design", "evaluate",
        "explain", "implications", "justify", "plan", "reasoning",
        "strategy", "trade-offs", "tradeoffs", "why",
    }
)

MULTI_PART_MARKERS = (
    "and also", "additionally", "step by step", "step-by-step",
    "edge cases", "first,", "second,", "then ",
)

_WORD_RE = re.compile(r"[a-z0-9][a-z0-9\-']*")
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")

# Score thresholds. Below MODERATE_THRESHOLD a request is simple, below
# COMPLEX_THRESHOLD it is moderate, otherwise complex.
MODERATE_THRESHOLD = 25
COMPLEX_THRESHOLD = 55


@dataclass(frozen=True)
class Classification:
    level: Complexity
    score: int
    reasons: tuple[str, ...] = field(default_factory=tuple)
    word_count: int = 0

    @property
    def difficulty(self) -> float:
        """Score normalised to 0..1, used by the demo providers."""
        return min(self.score, 100) / 100.0


def _keyword_hits(words: set[str], keywords: frozenset[str]) -> list[str]:
    return sorted(words & keywords)


def classify(prompt: str) -> Classification:
    """Classify *prompt* into a complexity level with an audit trail."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")

    text = prompt.lower()
    words = _WORD_RE.findall(text)
    word_set = set(words)
    word_count = len(words)
    score = 0
    reasons: list[str] = []

    # Length: longer requests usually carry more context to reason over.
    if word_count > 100:
        score += 45
        reasons.append(f"long prompt ({word_count} words)")
    elif word_count > 40:
        score += 30
        reasons.append(f"medium-long prompt ({word_count} words)")
    elif word_count >= 12:
        score += 15
        reasons.append(f"medium prompt ({word_count} words)")

    # Domain keywords, capped per category so keyword stuffing one
    # category cannot max out the score on its own.
    for label, keywords, points, cap in (
        ("code", CODE_KEYWORDS, 12, 36),
        ("maths", MATH_KEYWORDS, 12, 36),
        ("reasoning", REASONING_KEYWORDS, 10, 30),
    ):
        hits = _keyword_hits(word_set, keywords)
        if hits:
            gained = min(len(hits) * points, cap)
            score += gained
            reasons.append(f"{label} keywords: {', '.join(hits)} (+{gained})")

    # Dense numeric content suggests calculation rather than lookup.
    numbers = _NUMBER_RE.findall(text)
    if len(numbers) >= 4:
        score += 10
        reasons.append(f"{len(numbers)} numeric values (+10)")

    # Multi-part structure: several questions or sequenced sub-tasks.
    questions = prompt.count("?")
    if questions > 1:
        gained = min((questions - 1) * 8, 16)
        score += gained
        reasons.append(f"{questions} questions (+{gained})")

    markers = [m for m in MULTI_PART_MARKERS if m in text]
    if markers:
        gained = min(len(markers) * 8, 24)
        score += gained
        reasons.append(f"multi-part markers: {', '.join(markers)} (+{gained})")

    lines = [line for line in prompt.splitlines() if line.strip()]
    if len(lines) >= 4:
        score += 10
        reasons.append(f"{len(lines)} lines of structured input (+10)")

    score = min(score, 100)
    if score >= COMPLEX_THRESHOLD:
        level = Complexity.COMPLEX
    elif score >= MODERATE_THRESHOLD:
        level = Complexity.MODERATE
    else:
        level = Complexity.SIMPLE
        if not reasons:
            reasons.append("short prompt with no complexity signals")

    return Classification(
        level=level, score=score, reasons=tuple(reasons), word_count=word_count
    )
