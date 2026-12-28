"""Routing gateway: classify, check cache, enforce budget, call tier.

The gateway is the single entry point. For every request it records the
classification, the tier used, actual cost, and the counterfactual cost
of sending the same request to the premium tier, which is what savings
reporting compares against. Cache hits cost nothing and do not touch
the team budget.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .budgets import BudgetExceeded, BudgetManager
from .cache import ResponseCache
from .classifier import Classification, Complexity, classify
from .pricing import PriceTable, default_price_table
from .providers import TIER_ORDER, DemoProvider, cost_usd, default_providers, estimate_tokens

# Expected output length per complexity level, used only for the
# pre-call budget estimate. Deliberately generous so enforcement is
# conservative relative to actual spend.
EXPECTED_OUTPUT_TOKENS = {
    Complexity.SIMPLE: 80,
    Complexity.MODERATE: 200,
    Complexity.COMPLEX: 400,
}

DEFAULT_ROUTING: dict[Complexity, str] = {
    Complexity.SIMPLE: "economy",
    Complexity.MODERATE: "standard",
    Complexity.COMPLEX: "premium",
}


class RoutingTable:
    """Maps complexity levels to tier names."""

    def __init__(self, mapping: dict[Complexity, str] | None = None):
        self.mapping = dict(DEFAULT_ROUTING)
        if mapping:
            self.mapping.update(mapping)
        for level, tier_name in self.mapping.items():
            if tier_name not in TIER_ORDER:
                raise ValueError(f"unknown tier {tier_name!r} for {level.value}")

    def tier_for(self, level: Complexity) -> str:
        return self.mapping[level]


@dataclass
class RouteResult:
    prompt: str
    team: str
    classification: Classification
    tier_name: str
    model: str
    answer: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    premium_cost_usd: float  # counterfactual: same tokens on premium
    cached: bool = False
    cache_match: str | None = None  # "exact" or "similarity"
    budget_action: str = "none"  # "none" or "downgraded"
    requested_tier_name: str | None = None

    @property
    def savings_usd(self) -> float:
        return self.premium_cost_usd - self.cost_usd


@dataclass
class Gateway:
    routing: RoutingTable = field(default_factory=RoutingTable)
    cache: ResponseCache | None = field(default_factory=ResponseCache)
    budgets: BudgetManager = field(default_factory=BudgetManager)
    price_table: PriceTable = field(default_factory=default_price_table)
    providers: dict[str, DemoProvider] | None = None

    def __post_init__(self) -> None:
        if self.providers is None:
            self.providers = default_providers(self.price_table.tiers)

    def estimate_cost_usd(self, tier_name: str, prompt: str,
                          level: Complexity) -> float:
        return cost_usd(
            self.price_table[tier_name],
            estimate_tokens(prompt),
            EXPECTED_OUTPUT_TOKENS[level],
        )

    def _select_tier(self, team: str, desired: str, prompt: str,
                     level: Complexity) -> tuple[str, str]:
        """Apply budget enforcement; returns (tier_name, budget_action)."""
        budget = self.budgets.budget_for(team)
        estimate = self.estimate_cost_usd(desired, prompt, level)
        if budget.can_afford(estimate):
            return desired, "none"
        if budget.enforcement == "reject":
            budget.rejections += 1
            raise BudgetExceeded(team, estimate, budget.remaining_usd)
        # Downgrade: cheapest sufficient step down that fits, trying the
        # most capable affordable tier first.
        desired_index = TIER_ORDER.index(desired)
        for candidate in reversed(TIER_ORDER[:desired_index]):
            if budget.can_afford(self.estimate_cost_usd(candidate, prompt, level)):
                budget.downgrades += 1
                return candidate, "downgraded"
        budget.rejections += 1
        raise BudgetExceeded(team, estimate, budget.remaining_usd)

    def complete(
        self,
        prompt: str,
        team: str = "default",
        expected_keywords: tuple[str, ...] | None = None,
        difficulty: float | None = None,
        force_tier: str | None = None,
    ) -> RouteResult:
        """Route one request and return the answer with full cost detail.

        ``force_tier`` bypasses the routing table (used for the
        always-premium baseline); budget enforcement still applies.
        """
        classification = classify(prompt)
        desired = force_tier or self.routing.tier_for(classification.level)
        if desired not in self.price_table:
            raise ValueError(f"unknown tier {desired!r}")
        input_tokens = estimate_tokens(prompt)

        if self.cache is not None:
            lookup = self.cache.get(prompt)
            if lookup is not None:
                entry = lookup.entry
                output_tokens = estimate_tokens(entry.answer)
                return RouteResult(
                    prompt=prompt,
                    team=team,
                    classification=classification,
                    tier_name=entry.tier_name,
                    model=self.price_table[entry.tier_name].model,
                    answer=entry.answer,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    cost_usd=0.0,
                    premium_cost_usd=cost_usd(
                        self.price_table["premium"], input_tokens, output_tokens
                    ),
                    cached=True,
                    cache_match=lookup.match_type,
                    requested_tier_name=desired,
                )

        tier_name, budget_action = self._select_tier(
            team, desired, prompt, classification.level
        )
        tier = self.price_table[tier_name]
        answer = self.providers[tier_name].respond(
            prompt,
            expected_keywords=expected_keywords,
            difficulty=classification.difficulty if difficulty is None else difficulty,
        )
        output_tokens = estimate_tokens(answer)
        actual_cost = cost_usd(tier, input_tokens, output_tokens)
        self.budgets.record_spend(team, actual_cost)
        if self.cache is not None:
            self.cache.put(prompt, answer, tier_name, actual_cost)

        return RouteResult(
            prompt=prompt,
            team=team,
            classification=classification,
            tier_name=tier_name,
            model=tier.model,
            answer=answer,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=actual_cost,
            premium_cost_usd=cost_usd(
                self.price_table["premium"], input_tokens, output_tokens
            ),
            budget_action=budget_action,
            requested_tier_name=desired,
        )
