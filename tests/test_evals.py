import unittest

from llm_cost_autopilot.classifier import Classification, Complexity
from llm_cost_autopilot.evals import (
    run_quality_eval,
    score_answer,
    summarise_results,
)
from llm_cost_autopilot.router import RouteResult


def fake_result(cost, premium_cost, cached=False):
    return RouteResult(
        prompt="p", team="t",
        classification=Classification(Complexity.SIMPLE, 0),
        tier_name="economy", model="demo-economy-1", answer="a",
        input_tokens=10, output_tokens=10,
        cost_usd=cost, premium_cost_usd=premium_cost, cached=cached,
    )


class TestScoring(unittest.TestCase):
    def test_full_partial_and_no_coverage(self):
        self.assertEqual(score_answer("alpha beta", ("alpha", "beta")), 1.0)
        self.assertEqual(score_answer("alpha only", ("alpha", "beta")), 0.5)
        self.assertEqual(score_answer("nothing", ("alpha",)), 0.0)

    def test_scoring_is_case_insensitive(self):
        self.assertEqual(score_answer("Tokyo is the capital", ("tokyo",)), 1.0)

    def test_no_keywords_scores_full(self):
        self.assertEqual(score_answer("anything", ()), 1.0)


class TestSavingsMath(unittest.TestCase):
    def test_savings_totals_and_percentage(self):
        report = summarise_results([
            fake_result(0.10, 1.00),
            fake_result(0.00, 0.50, cached=True),
            fake_result(0.40, 0.50),
        ])
        self.assertEqual(report.requests, 3)
        self.assertEqual(report.cache_hits, 1)
        self.assertAlmostEqual(report.routed_cost_usd, 0.50)
        self.assertAlmostEqual(report.premium_cost_usd, 2.00)
        self.assertAlmostEqual(report.savings_usd, 1.50)
        self.assertAlmostEqual(report.savings_pct, 75.0)

    def test_empty_workload(self):
        report = summarise_results([])
        self.assertEqual(report.savings_pct, 0.0)


class TestQualityEval(unittest.TestCase):
    def test_eval_runs_all_cases(self):
        report = run_quality_eval()
        self.assertEqual(len(report.cases), 12)

    def test_routed_is_cheaper_than_premium(self):
        report = run_quality_eval()
        self.assertLess(report.routed_cost_usd, report.premium_cost_usd)
        self.assertGreater(report.savings_pct, 0)

    def test_quality_scores_in_range(self):
        report = run_quality_eval()
        self.assertGreaterEqual(report.routed_quality, 0.0)
        self.assertLessEqual(report.routed_quality, 1.0)
        self.assertGreaterEqual(report.premium_quality, 0.0)
        self.assertLessEqual(report.premium_quality, 1.0)

    def test_eval_is_deterministic(self):
        first = run_quality_eval()
        second = run_quality_eval()
        self.assertEqual(first.routed_quality, second.routed_quality)
        self.assertEqual(first.premium_quality, second.premium_quality)
        self.assertEqual(first.routed_cost_usd, second.routed_cost_usd)


if __name__ == "__main__":
    unittest.main()
