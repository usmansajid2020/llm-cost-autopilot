import unittest

from llm_cost_autopilot.budgets import BudgetExceeded, BudgetManager, TeamBudget


class TestBudgets(unittest.TestCase):
    def test_remaining_and_utilisation(self):
        budget = TeamBudget(team="eng", limit_usd=10.0, spent_usd=2.5)
        self.assertAlmostEqual(budget.remaining_usd, 7.5)
        self.assertAlmostEqual(budget.utilisation, 0.25)
        self.assertTrue(budget.can_afford(7.5))
        self.assertFalse(budget.can_afford(7.51))

    def test_invalid_limit_and_mode_rejected(self):
        with self.assertRaises(ValueError):
            TeamBudget(team="eng", limit_usd=0)
        with self.assertRaises(ValueError):
            TeamBudget(team="eng", limit_usd=1.0, enforcement="ignore")

    def test_unknown_team_gets_default_budget(self):
        manager = BudgetManager(default_limit_usd=5.0)
        budget = manager.budget_for("new-team")
        self.assertEqual(budget.limit_usd, 5.0)
        self.assertEqual(budget.enforcement, "downgrade")

    def test_record_spend(self):
        manager = BudgetManager()
        manager.add_team("eng", 1.0)
        manager.record_spend("eng", 0.25)
        manager.record_spend("eng", 0.25)
        budget = manager.budget_for("eng")
        self.assertAlmostEqual(budget.spent_usd, 0.5)
        self.assertEqual(budget.requests, 2)

    def test_negative_spend_rejected(self):
        manager = BudgetManager()
        with self.assertRaises(ValueError):
            manager.record_spend("eng", -0.01)

    def test_budget_exceeded_carries_context(self):
        error = BudgetExceeded("eng", 0.01, 0.002)
        self.assertEqual(error.team, "eng")
        self.assertIn("eng", str(error))


if __name__ == "__main__":
    unittest.main()
