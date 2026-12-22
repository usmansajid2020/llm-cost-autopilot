import unittest

from llm_cost_autopilot.providers import (
    TIERS,
    DemoProvider,
    cost_usd,
    estimate_tokens,
)


class TestProviders(unittest.TestCase):
    def test_tiers_ordered_by_price(self):
        prices = [TIERS[name].output_price_per_million for name in
                  ("economy", "standard", "premium")]
        self.assertEqual(prices, sorted(prices))

    def test_cost_math(self):
        premium = TIERS["premium"]
        # 1M input at $5 + 1M output at $15 = $20.
        self.assertAlmostEqual(cost_usd(premium, 1_000_000, 1_000_000), 20.0)
        economy = TIERS["economy"]
        self.assertAlmostEqual(cost_usd(economy, 1_000_000, 0), 0.20)

    def test_token_estimate(self):
        self.assertEqual(estimate_tokens(""), 1)
        self.assertEqual(estimate_tokens("abcd"), 1)
        self.assertEqual(estimate_tokens("a" * 40), 10)

    def test_deterministic_answers(self):
        provider = DemoProvider(TIERS["standard"])
        self.assertEqual(
            provider.respond("Explain caching"),
            provider.respond("Explain caching"),
        )

    def test_premium_answers_are_longer_than_economy(self):
        prompt = "Explain how database indexes work"
        economy = DemoProvider(TIERS["economy"]).respond(prompt)
        premium = DemoProvider(TIERS["premium"]).respond(prompt)
        self.assertGreater(len(premium), len(economy))

    def test_keyword_probability_rises_with_tier_and_falls_with_difficulty(self):
        economy = DemoProvider(TIERS["economy"])
        premium = DemoProvider(TIERS["premium"])
        self.assertGreater(
            premium.keyword_probability(0.5), economy.keyword_probability(0.5)
        )
        self.assertGreater(
            economy.keyword_probability(0.2), economy.keyword_probability(0.9)
        )

    def test_keyword_inclusion_is_deterministic(self):
        provider = DemoProvider(TIERS["standard"])
        kwargs = dict(
            expected_keywords=("alpha", "beta", "gamma"), difficulty=0.6
        )
        self.assertEqual(
            provider.respond("prompt", **kwargs),
            provider.respond("prompt", **kwargs),
        )


if __name__ == "__main__":
    unittest.main()
