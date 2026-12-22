import unittest

from llm_cost_autopilot.cache import ResponseCache, jaccard, normalize


class TestCache(unittest.TestCase):
    def setUp(self):
        self.cache = ResponseCache(similarity_threshold=0.85)
        self.cache.put(
            "What is the refund policy for annual plans?",
            "answer",
            "economy",
            0.001,
        )

    def test_normalize(self):
        self.assertEqual(normalize("  Hello,  WORLD! "), "hello world")

    def test_jaccard(self):
        self.assertEqual(jaccard(frozenset("ab"), frozenset("ab")), 1.0)
        self.assertEqual(jaccard(frozenset("a"), frozenset("b")), 0.0)
        self.assertAlmostEqual(
            jaccard(frozenset({"a", "b"}), frozenset({"a", "c"})), 1 / 3
        )

    def test_exact_hit_ignores_case_and_punctuation(self):
        lookup = self.cache.get("what is the refund policy for annual plans")
        self.assertIsNotNone(lookup)
        self.assertEqual(lookup.match_type, "exact")

    def test_similarity_hit_on_rewording(self):
        lookup = self.cache.get(
            "For annual plans, what is the refund policy please?"
        )
        # Token sets differ only by "please": 7/8 = 0.875 >= 0.85.
        self.assertIsNotNone(lookup)
        self.assertEqual(lookup.match_type, "similarity")

    def test_different_numbers_never_similarity_match(self):
        cache = ResponseCache(similarity_threshold=0.8)
        cache.put("What is the refund window of 30 days for annual plans",
                  "a", "economy", 0.001)
        lookup = cache.get("What is the refund window of 90 days for annual plans")
        self.assertIsNone(lookup)

    def test_miss_for_unrelated_prompt(self):
        self.assertIsNone(self.cache.get("How do I reset my password?"))

    def test_stats_and_savings(self):
        self.cache.get("What is the refund policy for annual plans?")
        self.cache.get("Something unrelated entirely about shipping")
        stats = self.cache.stats
        self.assertEqual(stats.exact_hits, 1)
        self.assertEqual(stats.misses, 1)
        self.assertAlmostEqual(stats.hit_rate, 0.5)
        self.assertAlmostEqual(stats.estimated_savings_usd, 0.001)

    def test_fifo_eviction(self):
        cache = ResponseCache(max_entries=2)
        cache.put("first prompt here", "a", "economy", 0.0)
        cache.put("second prompt here", "b", "economy", 0.0)
        cache.put("third prompt here", "c", "economy", 0.0)
        self.assertEqual(len(cache), 2)
        self.assertIsNone(cache.get("first prompt here"))

    def test_invalid_threshold_rejected(self):
        with self.assertRaises(ValueError):
            ResponseCache(similarity_threshold=1.5)


if __name__ == "__main__":
    unittest.main()
