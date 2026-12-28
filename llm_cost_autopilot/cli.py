"""Command line interface.

Subcommands:
  demo      run the demo workload and print cost, cache, budget, and
            quality-guard reports
  eval      run only the quality guard evaluation; supports JSON
            output and CI gate thresholds (--max-quality-drop,
            --min-savings) that exit non-zero when breached
  classify  show the complexity classification for one prompt
  tiers     list model tiers and pricing
  prices    show, validate, or write a price table config

demo, eval, and tiers accept --prices FILE to use a configurable
per-model price table (JSON) instead of the bundled demo pricing.

All figures come from deterministic demo providers with demo pricing;
they are simulation results, not measurements of any real model.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .budgets import BudgetExceeded, BudgetManager
from .cache import ResponseCache
from .classifier import classify
from .evals import (
    DEMO_WORKLOAD,
    check_quality_gate,
    run_quality_eval,
    summarise_results,
)
from .pricing import (
    PriceTable,
    PriceTableError,
    default_price_table,
    example_price_table_dict,
    load_price_table,
)
from .router import Gateway

DISCLAIMER = (
    "Note: deterministic demo providers with demo pricing; all figures "
    "are simulation results, not measurements of any real model."
)


def _disclaimer(table: PriceTable) -> str:
    if table.source == "bundled demo pricing":
        return DISCLAIMER
    return (
        f"Note: deterministic demo providers with prices from "
        f"{table.source}; answers are simulated, costs use your "
        "price table."
    )


def _money(value: float) -> str:
    return f"${value:.6f}"


def _truncate(text: str, width: int) -> str:
    return text if len(text) <= width else text[: width - 3] + "..."


def _price_table(args: argparse.Namespace) -> PriceTable:
    """Load --prices if given; argparse-style error (exit 2) if invalid."""
    path = getattr(args, "prices", None)
    if not path:
        return default_price_table()
    try:
        return load_price_table(path)
    except PriceTableError as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2)


def _print_price_table(table: PriceTable) -> None:
    print(f"Price table: {table.source}")
    print(
        f"{'tier':<10} {'model':<20} {'input $/1M':>11} "
        f"{'cached $/1M':>12} {'output $/1M':>12}  description"
    )
    for name in table.order:
        tier = table[name]
        cached = (
            f"{tier.cached_input_price_per_million:>12.2f}"
            if tier.cached_input_price_per_million is not None
            else f"{'-':>12}"
        )
        print(
            f"{tier.name:<10} {tier.model:<20} "
            f"{tier.input_price_per_million:>11.2f} {cached} "
            f"{tier.output_price_per_million:>12.2f}  {tier.description}"
        )


def cmd_tiers(args: argparse.Namespace) -> int:
    table = _price_table(args)
    _print_price_table(table)
    print()
    print(_disclaimer(table))
    return 0


def cmd_prices(args: argparse.Namespace) -> int:
    if args.action == "init":
        target = Path(args.output)
        if target.exists() and not args.force:
            print(
                f"error: {target} already exists (use --force to overwrite)",
                file=sys.stderr,
            )
            return 2
        target.write_text(
            json.dumps(example_price_table_dict(), indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Wrote example price table to {target}")
        print("Edit the model names and prices, then pass it with --prices.")
        return 0
    # show / validate both load the table; validate is the CI-friendly
    # spelling and prints a one-line verdict.
    table = _price_table(args)
    if args.action == "validate":
        print(f"OK: {table.source} is a valid price table")
        return 0
    if args.format == "json":
        print(json.dumps(table.to_dict(), indent=2))
    else:
        _print_price_table(table)
    return 0


def cmd_classify(args: argparse.Namespace) -> int:
    result = classify(args.prompt)
    print(f"level: {result.level.value}  score: {result.score}/100  "
          f"words: {result.word_count}")
    for reason in result.reasons:
        print(f"  - {reason}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    table = _price_table(args)
    report = run_quality_eval(price_table=table)
    gate = check_quality_gate(
        report,
        max_quality_drop_points=args.max_quality_drop,
        min_savings_pct=args.min_savings,
    )
    if args.format == "json":
        # Gate failures go to stderr so stdout stays parseable JSON.
        print(json.dumps(
            {
                "simulation": True,
                "note": _disclaimer(table),
                "price_table_source": table.source,
                **report.to_dict(),
                "gate": gate.to_dict(),
            },
            indent=2,
        ))
    else:
        print(f"{'case':<18} {'routed tier':<12} {'routed':>7} {'premium':>8}")
        for case in report.cases:
            print(
                f"{case.case.id:<18} {case.routed_tier:<12} "
                f"{case.routed_score:>7.2f} {case.premium_score:>8.2f}"
            )
        print()
        print(f"Routed quality:   {report.routed_quality:.1%}")
        print(f"Premium quality:  {report.premium_quality:.1%}")
        print(f"Quality delta:    {report.quality_delta_points:+.1f} points")
        print(f"Routed cost:      {_money(report.routed_cost_usd)}")
        print(f"Premium cost:     {_money(report.premium_cost_usd)}")
        print(f"Eval cost saving: {report.savings_pct:.1f}%")
        if args.max_quality_drop is not None or args.min_savings is not None:
            print(f"Quality gate:     {'passed' if gate.passed else 'FAILED'}")
        print()
        print(_disclaimer(table))
    for failure in gate.failures:
        print(f"Quality gate failed: {failure}", file=sys.stderr)
    return 0 if gate.passed else 1


def cmd_demo(args: argparse.Namespace) -> int:
    table = _price_table(args)
    budgets = BudgetManager(default_limit_usd=1.00)
    budgets.add_team("support", 1.00, enforcement="downgrade")
    budgets.add_team("marketing", 1.00, enforcement="downgrade")
    budgets.add_team("engineering", 1.00, enforcement="reject")
    cache = ResponseCache(similarity_threshold=0.85)
    gateway = Gateway(cache=cache, budgets=budgets, price_table=table)

    print("llm-cost-autopilot demo workload")
    print(_disclaimer(table))
    print()
    header = (
        f"{'#':>2}  {'team':<12} {'level':<9} {'tier':<9} "
        f"{'cost':>10} {'premium':>10}  prompt"
    )
    print(header)
    print("-" * len(header))

    results = []
    for index, (team, prompt) in enumerate(DEMO_WORKLOAD, start=1):
        result = gateway.complete(prompt, team=team)
        results.append(result)
        tier_label = result.tier_name + ("*" if result.cached else "")
        print(
            f"{index:>2}  {team:<12} {result.classification.level.value:<9} "
            f"{tier_label:<9} {_money(result.cost_usd):>10} "
            f"{_money(result.premium_cost_usd):>10}  {_truncate(prompt, 52)}"
        )
    print("(* served from cache)")

    savings = summarise_results(results)
    print()
    print("Savings vs always-premium (no cache):")
    print(f"  requests:        {savings.requests}")
    print(f"  routed cost:     {_money(savings.routed_cost_usd)}")
    print(f"  premium cost:    {_money(savings.premium_cost_usd)}")
    print(f"  saved:           {_money(savings.savings_usd)} "
          f"({savings.savings_pct:.1f}%)")

    stats = cache.stats
    print()
    print("Cache:")
    print(f"  exact hits:      {stats.exact_hits}")
    print(f"  similarity hits: {stats.similarity_hits}")
    print(f"  misses:          {stats.misses}")
    print(f"  hit rate:        {stats.hit_rate:.1%}")
    print(f"  est. saving:     {_money(stats.estimated_savings_usd)}")

    print()
    print("Team budgets:")
    for budget in budgets.all_budgets():
        print(
            f"  {budget.team:<12} spent {_money(budget.spent_usd)} of "
            f"${budget.limit_usd:.2f} ({budget.utilisation:.2%}), "
            f"{budget.requests} billed requests, "
            f"enforcement={budget.enforcement}"
        )

    print()
    print("Budget enforcement check (separate tiny-budget team):")
    tight = BudgetManager()
    tight.add_team("tight", limit_usd=0.001, enforcement="downgrade")
    tight_gateway = Gateway(cache=ResponseCache(), budgets=tight, price_table=table)
    complex_prompt = DEMO_WORKLOAD[11][1]
    downgraded = tight_gateway.complete(complex_prompt, team="tight")
    print(
        f"  complex request on $0.001 budget: requested "
        f"{downgraded.requested_tier_name}, served by "
        f"{downgraded.tier_name} ({downgraded.budget_action}), "
        f"cost {_money(downgraded.cost_usd)}"
    )
    tight.add_team("blocked", limit_usd=0.0000001, enforcement="reject")
    try:
        tight_gateway.complete("What is the capital of France?", team="blocked")
        print("  reject-mode request unexpectedly succeeded")
    except BudgetExceeded as error:
        print(f"  reject-mode request refused: {error}")

    print()
    report = run_quality_eval(price_table=table)
    print("Quality guard (built-in eval set, routed vs always-premium):")
    print(f"  routed quality:  {report.routed_quality:.1%}")
    print(f"  premium quality: {report.premium_quality:.1%}")
    print(f"  quality delta:   {report.quality_delta_points:+.1f} points")
    print(f"  eval saving:     {report.savings_pct:.1f}% "
          f"({_money(report.routed_cost_usd)} vs "
          f"{_money(report.premium_cost_usd)})")
    return 0


def _non_negative_float(value: str) -> float:
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value!r} is not a number")
    if number < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return number


def _percentage(value: str) -> float:
    number = _non_negative_float(value)
    if number > 100:
        raise argparse.ArgumentTypeError("must be between 0 and 100")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-cost-autopilot",
        description="Self-hosted LLM cost routing gateway core (demo providers).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    def add_prices(parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--prices", metavar="FILE",
            help="JSON price table config (see `prices init`); "
                 "defaults to bundled demo pricing",
        )

    demo_parser = subparsers.add_parser("demo", help="run the demo workload")
    add_prices(demo_parser)
    demo_parser.set_defaults(func=cmd_demo)
    eval_parser = subparsers.add_parser(
        "eval", help="run the quality guard eval"
    )
    eval_parser.add_argument(
        "--format", choices=("text", "json"), default="text",
        help="output format (default: text)",
    )
    eval_parser.add_argument(
        "--max-quality-drop", type=_non_negative_float, metavar="POINTS",
        help="fail (exit 1) if routed quality falls more than POINTS "
             "percentage points below always-premium",
    )
    eval_parser.add_argument(
        "--min-savings", type=_percentage, metavar="PCT",
        help="fail (exit 1) if the cost saving versus always-premium "
             "is below PCT percent",
    )
    add_prices(eval_parser)
    eval_parser.set_defaults(func=cmd_eval)
    classify_parser = subparsers.add_parser(
        "classify", help="classify one prompt"
    )
    classify_parser.add_argument("prompt")
    classify_parser.set_defaults(func=cmd_classify)
    tiers_parser = subparsers.add_parser(
        "tiers", help="list tiers and pricing"
    )
    add_prices(tiers_parser)
    tiers_parser.set_defaults(func=cmd_tiers)
    prices_parser = subparsers.add_parser(
        "prices", help="show, validate, or write a price table config"
    )
    prices_parser.add_argument(
        "action", choices=("show", "validate", "init"),
        help="show the resolved table, validate a config file, or "
             "write an editable example config",
    )
    add_prices(prices_parser)
    prices_parser.add_argument(
        "--format", choices=("text", "json"), default="text",
        help="output format for `prices show` (default: text)",
    )
    prices_parser.add_argument(
        "--output", default="prices.json", metavar="FILE",
        help="where `prices init` writes (default: prices.json)",
    )
    prices_parser.add_argument(
        "--force", action="store_true",
        help="let `prices init` overwrite an existing file",
    )
    prices_parser.set_defaults(func=cmd_prices)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
