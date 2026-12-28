import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from llm_cost_autopilot.cli import main
from llm_cost_autopilot.evals import run_quality_eval
from llm_cost_autopilot.pricing import (
    PriceTableError,
    default_price_table,
    example_price_table_dict,
    load_price_table,
    price_table_from_dict,
)
from llm_cost_autopilot.providers import TIERS, cost_usd
from llm_cost_autopilot.router import Gateway


def run_cli(*argv):
    buffer, errors = io.StringIO(), io.StringIO()
    with redirect_stdout(buffer), redirect_stderr(errors):
        code = main(list(argv))
    return code, buffer.getvalue(), errors.getvalue()


class TestPriceTable(unittest.TestCase):
    def test_default_matches_bundled_tiers(self):
        table = default_price_table()
        self.assertEqual(table["premium"].input_price_per_million, 5.0)
        self.assertEqual(table.order, ("economy", "standard", "premium"))

    def test_partial_override_merges_over_defaults(self):
        table = price_table_from_dict(
            {"tiers": {"premium": {"input_per_million": 3.0}}}
        )
        self.assertEqual(table["premium"].input_price_per_million, 3.0)
        self.assertEqual(table["premium"].output_price_per_million, 15.0)
        self.assertEqual(table["economy"].model, "demo-economy-1")

    def test_full_override_renames_model(self):
        table = price_table_from_dict(
            {"tiers": {"economy": {"model": "tiny-1", "quality": 0.4}}}
        )
        self.assertEqual(table["economy"].model, "tiny-1")
        self.assertEqual(table["economy"].quality, 0.4)

    def test_cached_input_pricing(self):
        table = price_table_from_dict(
            {"tiers": {"standard": {"cached_input_per_million": 0.1}}}
        )
        # 1M cached input at $0.10, nothing else.
        self.assertAlmostEqual(table.cost_usd("standard", 0, 0, 1_000_000), 0.1)
        # Without a cached price, cached input bills at input price.
        plain = default_price_table()
        self.assertAlmostEqual(plain.cost_usd("standard", 0, 0, 1_000_000), 1.0)
        tier = table["standard"]
        self.assertAlmostEqual(cost_usd(tier, 0, 0, 1_000_000), 0.1)

    def test_cached_price_can_be_cleared_with_null(self):
        table = price_table_from_dict(
            {"tiers": {"economy": {"cached_input_per_million": None}}}
        )
        self.assertIsNone(table["economy"].cached_input_price_per_million)

    def test_unknown_tier_rejected(self):
        with self.assertRaisesRegex(PriceTableError, "unknown tier"):
            price_table_from_dict({"tiers": {"cheap": {}}})

    def test_unknown_field_rejected_so_typos_fail_loudly(self):
        with self.assertRaisesRegex(PriceTableError, "unknown field"):
            price_table_from_dict(
                {"tiers": {"economy": {"input_price": 0.1}}}
            )

    def test_unknown_top_level_key_rejected(self):
        with self.assertRaisesRegex(PriceTableError, "unknown top-level"):
            price_table_from_dict({"models": {}})

    def test_negative_and_non_finite_prices_rejected(self):
        for value in (-1, float("inf"), float("nan"), "cheap", True):
            with self.assertRaises(PriceTableError):
                price_table_from_dict(
                    {"tiers": {"economy": {"input_per_million": value}}}
                )

    def test_quality_out_of_range_rejected(self):
        with self.assertRaisesRegex(PriceTableError, "quality"):
            price_table_from_dict({"tiers": {"economy": {"quality": 1.5}}})

    def test_empty_model_name_rejected(self):
        with self.assertRaises(PriceTableError):
            price_table_from_dict({"tiers": {"economy": {"model": "  "}}})

    def test_load_from_file_and_missing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prices.json"
            path.write_text(json.dumps(
                {"tiers": {"economy": {"input_per_million": 0.05}}}
            ))
            table = load_price_table(path)
            self.assertEqual(table["economy"].input_price_per_million, 0.05)
            self.assertEqual(table.source, str(path))
            with self.assertRaisesRegex(PriceTableError, "cannot read"):
                load_price_table(Path(tmp) / "missing.json")
            path.write_text("{not json")
            with self.assertRaisesRegex(PriceTableError, "invalid JSON"):
                load_price_table(path)

    def test_example_dict_round_trips(self):
        table = price_table_from_dict(example_price_table_dict())
        self.assertEqual(table["standard"].model, TIERS["standard"].model)

    def test_shipped_example_file_is_valid(self):
        example = (
            Path(__file__).resolve().parent.parent
            / "examples" / "prices.example.json"
        )
        table = load_price_table(example)
        self.assertEqual(table["economy"].model, "my-small-model")
        self.assertIsNotNone(
            table["premium"].cached_input_price_per_million
        )


class TestPriceTableIntegration(unittest.TestCase):
    def test_gateway_uses_configured_prices_and_model_names(self):
        table = price_table_from_dict(
            {"tiers": {"economy": {
                "model": "tiny-1",
                "input_per_million": 100.0,
                "output_per_million": 100.0,
            }}}
        )
        result = Gateway(price_table=table).complete(
            "What is the capital of France?", team="t"
        )
        self.assertEqual(result.model, "tiny-1")
        expected = (result.input_tokens + result.output_tokens) * 100 / 1e6
        self.assertAlmostEqual(result.cost_usd, expected)

    def test_eval_savings_react_to_prices(self):
        # Make premium nearly free: routing saving collapses.
        table = price_table_from_dict(
            {"tiers": {"premium": {
                "input_per_million": 0.01, "output_per_million": 0.01,
            }}}
        )
        cheap_premium = run_quality_eval(price_table=table)
        default = run_quality_eval()
        self.assertLess(cheap_premium.savings_pct, default.savings_pct)

    def test_cli_prices_init_validate_show(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = str(Path(tmp) / "prices.json")
            code, output, _ = run_cli("prices", "init", "--output", target)
            self.assertEqual(code, 0)
            self.assertIn("Wrote example", output)
            # Refuses to clobber without --force.
            code, _, errors = run_cli("prices", "init", "--output", target)
            self.assertEqual(code, 2)
            self.assertIn("already exists", errors)
            code, _, _ = run_cli(
                "prices", "init", "--output", target, "--force"
            )
            self.assertEqual(code, 0)
            code, output, _ = run_cli("prices", "validate", "--prices", target)
            self.assertEqual(code, 0)
            self.assertIn("valid price table", output)
            code, output, _ = run_cli(
                "prices", "show", "--prices", target, "--format", "json"
            )
            self.assertEqual(json.loads(output)["tiers"]["economy"]["model"],
                             "demo-economy-1")

    def test_cli_tiers_and_eval_accept_prices_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "p.json"
            path.write_text(json.dumps(
                {"tiers": {"economy": {"model": "tiny-1"}}}
            ))
            code, output, _ = run_cli("tiers", "--prices", str(path))
            self.assertEqual(code, 0)
            self.assertIn("tiny-1", output)
            code, output, _ = run_cli(
                "eval", "--format", "json", "--prices", str(path)
            )
            self.assertEqual(code, 0)
            self.assertIn("savings_pct", json.loads(output))

    def test_cli_invalid_prices_file_exits_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text(json.dumps({"tiers": {"nope": {}}}))
            with self.assertRaises(SystemExit) as caught:
                run_cli("tiers", "--prices", str(path))
            self.assertEqual(caught.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
