"""Model tiers and deterministic demo providers.

Prices are demo pricing for simulation only; they are in the same range
as published per-token prices for small, mid-size, and frontier models
but do not correspond to any specific vendor model. Demo providers
simulate answers locally: no network, no API key, and the same prompt
always produces the same answer from the same tier.

Simulated quality varies by tier and task difficulty. When expected
keywords are supplied (the evaluation harness does this), each keyword
is included with a probability derived from the tier's quality rating
minus the task difficulty, resolved deterministically by hashing. This
models the real effect the router trades off: cheaper tiers answer easy
work as well as premium ones and fall behind as difficulty rises.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass


@dataclass(frozen=True)
class Tier:
    name: str
    model: str
    input_price_per_million: float  # USD, demo pricing
    output_price_per_million: float  # USD, demo pricing
    quality: float  # 0..1 simulated capability rating
    description: str
    # Optional discounted price for cached input tokens; None means
    # cached input is billed at the normal input price.
    cached_input_price_per_million: float | None = None


TIERS: dict[str, Tier] = {
    "economy": Tier(
        name="economy",
        model="demo-economy-1",
        input_price_per_million=0.20,
        output_price_per_million=0.60,
        quality=0.55,
        description="Small fast model for lookups, extraction, and short answers",
    ),
    "standard": Tier(
        name="standard",
        model="demo-standard-1",
        input_price_per_million=1.00,
        output_price_per_million=3.00,
        quality=0.78,
        description="Mid-size model for explanations, summaries, and routine code",
    ),
    "premium": Tier(
        name="premium",
        model="demo-premium-1",
        input_price_per_million=5.00,
        output_price_per_million=15.00,
        quality=0.95,
        description="Frontier model for hard reasoning and complex code",
    ),
}

# Cheapest to most expensive; used for budget downgrades.
TIER_ORDER: tuple[str, ...] = ("economy", "standard", "premium")


def estimate_tokens(text: str) -> int:
    """Rough token estimate at four characters per token."""
    return max(1, (len(text) + 3) // 4)


def cost_usd(
    tier: Tier,
    input_tokens: int,
    output_tokens: int,
    cached_input_tokens: int = 0,
) -> float:
    cached_price = (
        tier.cached_input_price_per_million
        if tier.cached_input_price_per_million is not None
        else tier.input_price_per_million
    )
    return (
        input_tokens * tier.input_price_per_million
        + cached_input_tokens * cached_price
        + output_tokens * tier.output_price_per_million
    ) / 1_000_000


def _uniform(*parts: str) -> float:
    """Deterministic pseudo-random value in [0, 1) from string parts."""
    digest = hashlib.sha256("\x00".join(parts).encode("utf-8")).hexdigest()
    return int(digest[:8], 16) / 0xFFFFFFFF


class DemoProvider:
    """A deterministic simulated provider for one tier."""

    def __init__(self, tier: Tier):
        self.tier = tier

    def keyword_probability(self, difficulty: float) -> float:
        """Probability that one expected point appears in the answer."""
        p = 0.72 + (self.tier.quality - difficulty) * 0.9
        return max(0.05, min(0.99, p))

    def respond(
        self,
        prompt: str,
        expected_keywords: tuple[str, ...] | None = None,
        difficulty: float = 0.5,
    ) -> str:
        topic = " ".join(prompt.split()[:10]).rstrip("?.!,")
        if expected_keywords:
            p = self.keyword_probability(difficulty)
            included = [
                kw
                for kw in expected_keywords
                if _uniform(self.tier.name, prompt, kw) < p
            ]
            if included:
                body = "Key points: " + ", ".join(included) + "."
            else:
                body = "A general answer without the specific points requested."
            return f"[simulated {self.tier.model} answer] {body}"

        if self.tier.name == "economy":
            return f"[simulated {self.tier.model} answer] Short answer about: {topic}."
        if self.tier.name == "standard":
            return (
                f"[simulated {self.tier.model} answer] Answer about: {topic}. "
                "Includes the main points with brief supporting detail and "
                "one concrete example."
            )
        return (
            f"[simulated {self.tier.model} answer] Detailed answer about: "
            f"{topic}. Covers the background, works through the reasoning "
            "step by step, weighs the alternatives and their trade-offs, "
            "notes edge cases, and ends with a recommendation."
        )


def default_providers(tiers: dict[str, Tier] | None = None) -> dict[str, DemoProvider]:
    """Demo providers for the given tiers (bundled demo tiers by default)."""
    return {
        name: DemoProvider(tier)
        for name, tier in (tiers or TIERS).items()
    }
