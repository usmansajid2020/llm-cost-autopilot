import io
import unittest
from contextlib import redirect_stdout

from llm_cost_autopilot.cli import main


def run_cli(*argv):
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        exit_code = main(list(argv))
    return exit_code, buffer.getvalue()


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
