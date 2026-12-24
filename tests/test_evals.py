import unittest

from llm_cost_autopilot.classifier import Classification, Complexity
from llm_cost_autopilot.evals import (
    EvalCase,
    EvalCaseResult,
    QualityReport,
    check_quality_gate,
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


def fake_report(routed_score, premium_score, routed_cost, premium_cost):
    case = EvalCase("case", "prompt", ("kw",), 0.5)
    return QualityReport(cases=[EvalCaseResult(
        case=case, routed_tier="economy",
        routed_score=routed_score, premium_score=premium_score,
        routed_cost_usd=routed_cost, premium_cost_usd=premium_cost,
    )])


class TestQualityGate(unittest.TestCase):
    def test_no_thresholds_passes(self):
        gate = check_quality_gate(fake_report(0.5, 1.0, 0.9, 1.0))
        self.assertTrue(gate.passed)
        self.assertEqual(gate.failures, [])

    def test_drop_within_limit_passes(self):
        # Delta is -10 points; a 10-point limit allows it exactly.
        gate = check_quality_gate(
            fake_report(0.8, 0.9, 0.4, 1.0), max_quality_drop_points=10
        )
        self.assertTrue(gate.passed)

    def test_drop_beyond_limit_fails(self):
        gate = check_quality_gate(
            fake_report(0.8, 0.9, 0.4, 1.0), max_quality_drop_points=5
        )
        self.assertFalse(gate.passed)
        self.assertIn("allowed drop of 5.0", gate.failures[0])

    def test_routed_better_than_premium_passes_zero_limit(self):
        gate = check_quality_gate(
            fake_report(0.95, 0.9, 0.4, 1.0), max_quality_drop_points=0
        )
        self.assertTrue(gate.passed)

    def test_savings_below_minimum_fails(self):
        gate = check_quality_gate(
            fake_report(0.9, 0.9, 0.8, 1.0), min_savings_pct=50
        )
        self.assertFalse(gate.passed)
        self.assertIn("below the required minimum of 50.0%", gate.failures[0])

    def test_both_thresholds_can_fail_together(self):
        gate = check_quality_gate(
            fake_report(0.5, 1.0, 0.9, 1.0),
            max_quality_drop_points=10, min_savings_pct=50,
        )
        self.assertEqual(len(gate.failures), 2)

    def test_invalid_thresholds_rejected(self):
        report = fake_report(0.9, 0.9, 0.4, 1.0)
        with self.assertRaises(ValueError):
            check_quality_gate(report, max_quality_drop_points=-1)
        with self.assertRaises(ValueError):
            check_quality_gate(report, min_savings_pct=101)

    def test_report_to_dict_shape(self):
        data = fake_report(0.8, 0.9, 0.4, 1.0).to_dict()
        self.assertEqual(data["quality_delta_points"], -10.0)
        self.assertEqual(data["savings_pct"], 60.0)
        self.assertEqual(data["cases"][0]["id"], "case")
        self.assertEqual(data["cases"][0]["routed_tier"], "economy")


if __name__ == "__main__":
    unittest.main()
