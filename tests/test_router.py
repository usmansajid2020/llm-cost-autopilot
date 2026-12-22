import unittest

from llm_cost_autopilot.budgets import BudgetExceeded, BudgetManager
from llm_cost_autopilot.cache import ResponseCache
from llm_cost_autopilot.classifier import Complexity
from llm_cost_autopilot.router import Gateway, RoutingTable

SIMPLE = "What is the capital of France?"
COMPLEX = (
    "Write a Python function to parse a CSV file with quoted fields, "
    "handle edge cases such as empty rows and mismatched columns, then "
    "explain the algorithm step by step and debug the regex it uses"
)


def make_gateway(**kwargs):
    kwargs.setdefault("cache", ResponseCache())
    kwargs.setdefault("budgets", BudgetManager(default_limit_usd=100.0))
    return Gateway(**kwargs)


class TestRouting(unittest.TestCase):
    def test_simple_routes_to_economy(self):
        result = make_gateway().complete(SIMPLE, team="eng")
        self.assertEqual(result.tier_name, "economy")
        self.assertEqual(result.classification.level, Complexity.SIMPLE)

    def test_complex_routes_to_premium(self):
        result = make_gateway().complete(COMPLEX, team="eng")
        self.assertEqual(result.tier_name, "premium")
        self.assertAlmostEqual(result.savings_usd, 0.0)

    def test_economy_cheaper_than_premium_counterfactual(self):
        result = make_gateway().complete(SIMPLE, team="eng")
        self.assertLess(result.cost_usd, result.premium_cost_usd)
        self.assertGreater(result.savings_usd, 0)

    def test_custom_routing_table(self):
        routing = RoutingTable({Complexity.SIMPLE: "standard"})
        result = make_gateway(routing=routing).complete(SIMPLE, team="eng")
        self.assertEqual(result.tier_name, "standard")

    def test_unknown_tier_in_routing_table_rejected(self):
        with self.assertRaises(ValueError):
            RoutingTable({Complexity.SIMPLE: "nonexistent"})

    def test_force_tier_bypasses_routing(self):
        result = make_gateway().complete(SIMPLE, team="eng", force_tier="premium")
        self.assertEqual(result.tier_name, "premium")

    def test_repeat_request_served_from_cache_at_zero_cost(self):
        gateway = make_gateway()
        first = gateway.complete(SIMPLE, team="eng")
        second = gateway.complete(SIMPLE, team="eng")
        self.assertFalse(first.cached)
        self.assertTrue(second.cached)
        self.assertEqual(second.cache_match, "exact")
        self.assertEqual(second.cost_usd, 0.0)
        self.assertEqual(second.answer, first.answer)

    def test_cache_can_be_disabled(self):
        gateway = make_gateway(cache=None)
        gateway.complete(SIMPLE, team="eng")
        second = gateway.complete(SIMPLE, team="eng")
        self.assertFalse(second.cached)
        self.assertGreater(second.cost_usd, 0)


class TestBudgetEnforcement(unittest.TestCase):
    def test_reject_mode_raises_when_over_budget(self):
        budgets = BudgetManager()
        budgets.add_team("eng", limit_usd=0.000001, enforcement="reject")
        gateway = make_gateway(budgets=budgets)
        with self.assertRaises(BudgetExceeded):
            gateway.complete(COMPLEX, team="eng")
        self.assertEqual(budgets.budget_for("eng").rejections, 1)

    def test_downgrade_mode_steps_down_to_affordable_tier(self):
        budgets = BudgetManager()
        # Premium estimate for a complex request is about $0.006; a
        # $0.001 budget fits the economy estimate (about $0.00025).
        budgets.add_team("eng", limit_usd=0.001, enforcement="downgrade")
        gateway = make_gateway(budgets=budgets)
        result = gateway.complete(COMPLEX, team="eng")
        self.assertEqual(result.tier_name, "economy")
        self.assertEqual(result.budget_action, "downgraded")
        self.assertEqual(result.requested_tier_name, "premium")
        self.assertEqual(budgets.budget_for("eng").downgrades, 1)

    def test_downgrade_mode_rejects_when_nothing_fits(self):
        budgets = BudgetManager()
        budgets.add_team("eng", limit_usd=0.0000001, enforcement="downgrade")
        gateway = make_gateway(budgets=budgets)
        with self.assertRaises(BudgetExceeded):
            gateway.complete(SIMPLE, team="eng")

    def test_spend_is_recorded_per_team(self):
        budgets = BudgetManager(default_limit_usd=100.0)
        gateway = make_gateway(budgets=budgets)
        result = gateway.complete(SIMPLE, team="support")
        budget = budgets.budget_for("support")
        self.assertAlmostEqual(budget.spent_usd, result.cost_usd)
        self.assertEqual(budget.requests, 1)

    def test_cache_hit_does_not_spend_budget(self):
        budgets = BudgetManager(default_limit_usd=100.0)
        gateway = make_gateway(budgets=budgets)
        gateway.complete(SIMPLE, team="eng")
        spent_after_first = budgets.budget_for("eng").spent_usd
        gateway.complete(SIMPLE, team="eng")
        self.assertAlmostEqual(
            budgets.budget_for("eng").spent_usd, spent_after_first
        )


if __name__ == "__main__":
    unittest.main()
