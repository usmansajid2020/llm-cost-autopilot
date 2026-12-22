"""Per-team spend budgets with enforcement.

Each team has a spend limit for the current period and an enforcement
mode for requests whose estimated cost exceeds what remains:

- ``reject``: the request is refused with :class:`BudgetExceeded`.
- ``downgrade``: the gateway retries on cheaper tiers and only refuses
  when even the cheapest tier does not fit.

Spend is recorded at actual cost after each call. Enforcement checks the
pre-call estimate, which assumes a generous output length, so recorded
spend normally stays inside the limit.
"""

from __future__ import annotations

from dataclasses import dataclass

ENFORCEMENT_MODES = ("reject", "downgrade")


class BudgetExceeded(Exception):
    """Raised when a request does not fit a team's remaining budget."""

    def __init__(self, team: str, estimated_cost_usd: float, remaining_usd: float):
        self.team = team
        self.estimated_cost_usd = estimated_cost_usd
        self.remaining_usd = remaining_usd
        super().__init__(
            f"team {team!r} budget exceeded: estimated "
            f"${estimated_cost_usd:.6f} with ${remaining_usd:.6f} remaining"
        )


@dataclass
class TeamBudget:
    team: str
    limit_usd: float
    enforcement: str = "downgrade"
    spent_usd: float = 0.0
    requests: int = 0
    downgrades: int = 0
    rejections: int = 0

    def __post_init__(self) -> None:
        if self.limit_usd <= 0:
            raise ValueError("limit_usd must be positive")
        if self.enforcement not in ENFORCEMENT_MODES:
            raise ValueError(
                f"enforcement must be one of {ENFORCEMENT_MODES}, "
                f"got {self.enforcement!r}"
            )

    @property
    def remaining_usd(self) -> float:
        return max(0.0, self.limit_usd - self.spent_usd)

    @property
    def utilisation(self) -> float:
        return self.spent_usd / self.limit_usd if self.limit_usd else 0.0

    def can_afford(self, cost_usd: float) -> bool:
        return cost_usd <= self.remaining_usd


class BudgetManager:
    """Registry of team budgets. Unknown teams get the default budget."""

    def __init__(self, default_limit_usd: float = 10.0,
                 default_enforcement: str = "downgrade"):
        self.default_limit_usd = default_limit_usd
        self.default_enforcement = default_enforcement
        self._budgets: dict[str, TeamBudget] = {}

    def add_team(self, team: str, limit_usd: float,
                 enforcement: str = "downgrade") -> TeamBudget:
        budget = TeamBudget(team=team, limit_usd=limit_usd,
                            enforcement=enforcement)
        self._budgets[team] = budget
        return budget

    def budget_for(self, team: str) -> TeamBudget:
        if team not in self._budgets:
            self.add_team(team, self.default_limit_usd, self.default_enforcement)
        return self._budgets[team]

    def record_spend(self, team: str, cost_usd: float) -> TeamBudget:
        if cost_usd < 0:
            raise ValueError("cost_usd must not be negative")
        budget = self.budget_for(team)
        budget.spent_usd += cost_usd
        budget.requests += 1
        return budget

    def all_budgets(self) -> list[TeamBudget]:
        return [self._budgets[name] for name in sorted(self._budgets)]
