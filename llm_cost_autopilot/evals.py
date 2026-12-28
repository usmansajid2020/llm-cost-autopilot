"""Quality guard and savings reporting.

The quality guard runs a built-in evaluation set twice: once through
normal routing and once forced to the premium tier. Answers are scored
by expected-keyword coverage, and the report puts the quality delta
next to the cost saving so routing changes can be judged on both. With
the bundled demo providers this is a simulation; the same harness works
against real providers by swapping the provider implementations.

Savings reporting compares actual routed cost against the counterfactual
cost of sending every request to premium with no cache.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .budgets import BudgetManager
from .pricing import PriceTable
from .router import Gateway, RouteResult


@dataclass(frozen=True)
class EvalCase:
    id: str
    prompt: str
    expected_keywords: tuple[str, ...]
    difficulty: float  # 0..1, fed to the demo provider simulation


EVAL_SET: tuple[EvalCase, ...] = (
    EvalCase("capital", "What is the capital of Japan?",
             ("tokyo",), 0.15),
    EvalCase("translate", "Translate 'good morning' to Spanish",
             ("buenos", "días"), 0.15),
    EvalCase("arithmetic", "Calculate 15% of 240",
             ("36",), 0.20),
    EvalCase("define", "What does HTTP stand for?",
             ("hypertext", "transfer", "protocol"), 0.20),
    EvalCase("summarise",
             "Summarise in two sentences why regular backups matter for "
             "a small business that stores customer records on one server",
             ("data loss", "recovery", "ransomware"), 0.55),
    EvalCase("explain-indexes",
             "Explain why database indexes speed up reads but slow down "
             "writes, and compare B-tree and hash indexes",
             ("lookup", "insert", "storage", "range"), 0.65),
    EvalCase("email-draft",
             "Draft a polite email to a customer explaining that their "
             "delivery is delayed by two days and offering a refund of "
             "the shipping charge",
             ("apologise", "delay", "refund", "shipping"), 0.50),
    EvalCase("sql-query",
             "Write a SQL query that returns the top 5 customers by "
             "total order value in the last 90 days, joining orders to "
             "customers and grouping by customer",
             ("join", "group by", "order by", "limit"), 0.70),
    EvalCase("debug-code",
             "Debug this Python function and explain the bug step by "
             "step: it should return the average of a list but raises "
             "ZeroDivisionError on empty input and mutates the list "
             "while iterating over it in the loop",
             ("empty", "division", "mutation", "copy"), 0.85),
    EvalCase("system-design",
             "Design a rate limiting strategy for a public API and "
             "evaluate the trade-offs between token bucket and sliding "
             "window approaches under bursty traffic, then plan the "
             "rollout step by step",
             ("token bucket", "sliding window", "burst", "fairness",
              "monitoring"), 0.90),
    EvalCase("proof",
             "Prove the theorem that the square root of 2 is irrational "
             "step by step and justify each step of the reasoning",
             ("contradiction", "even", "fraction", "lowest terms"), 0.90),
    EvalCase("migration-plan",
             "Plan a database migration from MySQL to PostgreSQL for a "
             "production system, compare downtime strategies, analyse "
             "the risks, and explain the rollback plan step by step",
             ("replication", "cutover", "rollback", "validation",
              "downtime"), 0.88),
)


def score_answer(answer: str, expected_keywords: Sequence[str]) -> float:
    """Fraction of expected keywords present in the answer (0..1)."""
    if not expected_keywords:
        return 1.0
    lowered = answer.lower()
    found = sum(1 for kw in expected_keywords if kw.lower() in lowered)
    return found / len(expected_keywords)


@dataclass
class EvalCaseResult:
    case: EvalCase
    routed_tier: str
    routed_score: float
    premium_score: float
    routed_cost_usd: float
    premium_cost_usd: float


@dataclass
class QualityReport:
    cases: list[EvalCaseResult]

    @property
    def routed_quality(self) -> float:
        return sum(c.routed_score for c in self.cases) / len(self.cases)

    @property
    def premium_quality(self) -> float:
        return sum(c.premium_score for c in self.cases) / len(self.cases)

    @property
    def quality_delta_points(self) -> float:
        """Routed minus premium quality, in percentage points."""
        return (self.routed_quality - self.premium_quality) * 100

    @property
    def routed_cost_usd(self) -> float:
        return sum(c.routed_cost_usd for c in self.cases)

    @property
    def premium_cost_usd(self) -> float:
        return sum(c.premium_cost_usd for c in self.cases)

    @property
    def savings_pct(self) -> float:
        if self.premium_cost_usd == 0:
            return 0.0
        return (1 - self.routed_cost_usd / self.premium_cost_usd) * 100

    def to_dict(self) -> dict:
        """Machine-readable summary plus per-case results."""
        return {
            "cases": [
                {
                    "id": case.case.id,
                    "routed_tier": case.routed_tier,
                    "routed_score": round(case.routed_score, 4),
                    "premium_score": round(case.premium_score, 4),
                    "routed_cost_usd": round(case.routed_cost_usd, 6),
                    "premium_cost_usd": round(case.premium_cost_usd, 6),
                }
                for case in self.cases
            ],
            "routed_quality": round(self.routed_quality, 4),
            "premium_quality": round(self.premium_quality, 4),
            "quality_delta_points": round(self.quality_delta_points, 2),
            "routed_cost_usd": round(self.routed_cost_usd, 6),
            "premium_cost_usd": round(self.premium_cost_usd, 6),
            "savings_pct": round(self.savings_pct, 2),
        }


@dataclass
class QualityGateResult:
    """Outcome of checking a quality report against gate thresholds."""

    failures: list[str]
    max_quality_drop_points: float | None = None
    min_savings_pct: float | None = None

    @property
    def passed(self) -> bool:
        return not self.failures

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "max_quality_drop_points": self.max_quality_drop_points,
            "min_savings_pct": self.min_savings_pct,
            "failures": list(self.failures),
        }


def check_quality_gate(
    report: QualityReport,
    *,
    max_quality_drop_points: float | None = None,
    min_savings_pct: float | None = None,
) -> QualityGateResult:
    """Check routed quality and savings against optional thresholds.

    ``max_quality_drop_points`` is how far routed quality may fall
    below the always-premium baseline, in percentage points (a delta
    of -8.3 points needs a limit of at least 8.3 to pass).
    ``min_savings_pct`` is the minimum cost saving versus premium.
    Either threshold may be omitted; with neither, the gate passes.
    Intended for CI: fail the build when a routing change trades away
    too much quality or stops saving money.
    """
    if max_quality_drop_points is not None and max_quality_drop_points < 0:
        raise ValueError("max_quality_drop_points must be >= 0")
    if min_savings_pct is not None and not 0 <= min_savings_pct <= 100:
        raise ValueError("min_savings_pct must be between 0 and 100")

    failures = []
    if max_quality_drop_points is not None:
        drop = -report.quality_delta_points
        if drop > max_quality_drop_points:
            failures.append(
                f"quality delta {report.quality_delta_points:+.1f} points "
                f"exceeds the allowed drop of "
                f"{max_quality_drop_points:.1f} points"
            )
    if min_savings_pct is not None and report.savings_pct < min_savings_pct:
        failures.append(
            f"cost saving {report.savings_pct:.1f}% is below the "
            f"required minimum of {min_savings_pct:.1f}%"
        )
    return QualityGateResult(
        failures=failures,
        max_quality_drop_points=max_quality_drop_points,
        min_savings_pct=min_savings_pct,
    )


def run_quality_eval(
    cases: Sequence[EvalCase] = EVAL_SET,
    price_table: PriceTable | None = None,
) -> QualityReport:
    """Score routed vs always-premium answers on the evaluation set.

    Cache is disabled and budgets are effectively unlimited so the
    comparison isolates routing quality.
    """
    kwargs = {} if price_table is None else {"price_table": price_table}
    routed_gateway = Gateway(
        cache=None, budgets=BudgetManager(1_000_000.0), **kwargs
    )
    premium_gateway = Gateway(
        cache=None, budgets=BudgetManager(1_000_000.0), **kwargs
    )
    results = []
    for case in cases:
        routed = routed_gateway.complete(
            case.prompt, team="eval",
            expected_keywords=case.expected_keywords,
            difficulty=case.difficulty,
        )
        premium = premium_gateway.complete(
            case.prompt, team="eval",
            expected_keywords=case.expected_keywords,
            difficulty=case.difficulty,
            force_tier="premium",
        )
        results.append(
            EvalCaseResult(
                case=case,
                routed_tier=routed.tier_name,
                routed_score=score_answer(routed.answer, case.expected_keywords),
                premium_score=score_answer(premium.answer, case.expected_keywords),
                routed_cost_usd=routed.cost_usd,
                premium_cost_usd=premium.cost_usd,
            )
        )
    return QualityReport(cases=results)


@dataclass
class SavingsReport:
    requests: int
    cache_hits: int
    routed_cost_usd: float
    premium_cost_usd: float

    @property
    def savings_usd(self) -> float:
        return self.premium_cost_usd - self.routed_cost_usd

    @property
    def savings_pct(self) -> float:
        if self.premium_cost_usd == 0:
            return 0.0
        return self.savings_usd / self.premium_cost_usd * 100


def summarise_results(results: Sequence[RouteResult]) -> SavingsReport:
    return SavingsReport(
        requests=len(results),
        cache_hits=sum(1 for r in results if r.cached),
        routed_cost_usd=sum(r.cost_usd for r in results),
        premium_cost_usd=sum(r.premium_cost_usd for r in results),
    )


# Demo workload: (team, prompt). Mixes simple lookups, moderate work,
# complex requests, an exact repeat, and a reworded repeat so routing,
# caching, and savings all show up in one run.
DEMO_WORKLOAD: tuple[tuple[str, str], ...] = (
    ("support", "What is the capital of France?"),
    ("support", "Translate 'thank you very much' to German"),
    ("support", "What is the refund policy for annual plans?"),
    ("support", "What is the refund policy for annual plans?"),
    ("support", "For annual plans, what is the refund policy please?"),
    ("support", "Calculate 15% of 240"),
    ("marketing",
     "Draft a short product announcement for a new invoicing feature "
     "aimed at freelancers, mentioning automatic reminders"),
    ("marketing",
     "Explain why short subject lines improve email open rates and "
     "compare three styles for a product launch campaign"),
    ("engineering",
     "Explain why database indexes speed up reads but slow down "
     "writes, and compare B-tree and hash indexes for a typical web "
     "application workload"),
    ("engineering",
     "Write a SQL query that returns the top 5 customers by total "
     "order value in the last 90 days, joining orders to customers"),
    ("engineering",
     "Write a Python function to parse a CSV file with quoted fields, "
     "handle edge cases such as empty rows and mismatched columns, "
     "then explain the algorithm step by step and debug the regex"),
    ("engineering",
     "Design a rate limiting strategy for a public API, evaluate the "
     "trade-offs between token bucket and sliding window approaches, "
     "analyse failure modes, and plan the rollout step by step"),
    ("support", "How do I reset my password?"),
    ("marketing", "List five synonyms for 'fast'"),
)
