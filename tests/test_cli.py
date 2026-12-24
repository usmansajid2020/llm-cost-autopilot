import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout

from llm_cost_autopilot.cli import main


def run_cli(*argv):
    buffer = io.StringIO()
    errors = io.StringIO()
    with redirect_stdout(buffer), redirect_stderr(errors):
        exit_code = main(list(argv))
    return exit_code, buffer.getvalue()


def run_cli_with_stderr(*argv):
    buffer = io.StringIO()
    errors = io.StringIO()
    with redirect_stdout(buffer), redirect_stderr(errors):
        exit_code = main(list(argv))
    return exit_code, buffer.getvalue(), errors.getvalue()


class TestCli(unittest.TestCase):
    def test_demo_runs_and_reports_savings(self):
        exit_code, output = run_cli("demo")
        self.assertEqual(exit_code, 0)
        self.assertIn("Savings vs always-premium", output)
        self.assertIn("Quality guard", output)
        self.assertIn("simulation", output)

    def test_eval_command(self):
        exit_code, output = run_cli("eval")
        self.assertEqual(exit_code, 0)
        self.assertIn("Quality delta", output)

    def test_eval_json_output_is_parseable(self):
        exit_code, output = run_cli("eval", "--format", "json")
        self.assertEqual(exit_code, 0)
        data = json.loads(output)
        self.assertTrue(data["simulation"])
        self.assertEqual(len(data["cases"]), 12)
        self.assertIn("quality_delta_points", data)
        self.assertTrue(data["gate"]["passed"])

    def test_eval_gate_passes_within_limits(self):
        # Built-in eval: about -8.3 points delta, about 61% saving.
        exit_code, output = run_cli(
            "eval", "--max-quality-drop", "10", "--min-savings", "50"
        )
        self.assertEqual(exit_code, 0)
        self.assertIn("Quality gate:     passed", output)

    def test_eval_gate_failure_exits_nonzero(self):
        exit_code, _output, errors = run_cli_with_stderr(
            "eval", "--max-quality-drop", "5"
        )
        self.assertEqual(exit_code, 1)
        self.assertIn("Quality gate failed", errors)

    def test_eval_gate_failure_keeps_json_stdout_parseable(self):
        exit_code, output, errors = run_cli_with_stderr(
            "eval", "--format", "json", "--min-savings", "90"
        )
        self.assertEqual(exit_code, 1)
        data = json.loads(output)
        self.assertFalse(data["gate"]["passed"])
        self.assertIn("Quality gate failed", errors)

    def test_eval_rejects_invalid_gate_values(self):
        for argv in (
            ("eval", "--max-quality-drop", "-1"),
            ("eval", "--min-savings", "101"),
            ("eval", "--min-savings", "abc"),
        ):
            with self.assertRaises(SystemExit) as caught:
                run_cli(*argv)
            self.assertEqual(caught.exception.code, 2)

    def test_classify_command(self):
        exit_code, output = run_cli("classify", "What is the capital of France?")
        self.assertEqual(exit_code, 0)
        self.assertIn("simple", output)

    def test_tiers_command(self):
        exit_code, output = run_cli("tiers")
        self.assertEqual(exit_code, 0)
        self.assertIn("demo-premium-1", output)


if __name__ == "__main__":
    unittest.main()
