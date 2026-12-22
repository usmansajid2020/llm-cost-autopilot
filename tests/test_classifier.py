import unittest

from llm_cost_autopilot.classifier import Complexity, classify


class TestClassifier(unittest.TestCase):
    def test_short_factual_question_is_simple(self):
        result = classify("What is the capital of France?")
        self.assertEqual(result.level, Complexity.SIMPLE)

    def test_translation_is_simple(self):
        result = classify("Translate 'thank you very much' to German")
        self.assertEqual(result.level, Complexity.SIMPLE)

    def test_simple_arithmetic_is_simple(self):
        result = classify("Calculate 15% of 240")
        self.assertEqual(result.level, Complexity.SIMPLE)

    def test_explanation_request_is_at_least_moderate(self):
        result = classify(
            "Explain why database indexes speed up reads but slow down "
            "writes, and compare B-tree and hash indexes for a typical "
            "web application workload"
        )
        self.assertIn(result.level, (Complexity.MODERATE, Complexity.COMPLEX))

    def test_code_with_edge_cases_is_complex(self):
        result = classify(
            "Write a Python function to parse a CSV file with quoted "
            "fields, handle edge cases such as empty rows and mismatched "
            "columns, then explain the algorithm step by step and debug "
            "the regex it uses for field splitting"
        )
        self.assertEqual(result.level, Complexity.COMPLEX)

    def test_proof_request_scores_above_simple(self):
        result = classify(
            "Prove the theorem about matrix variance step by step and "
            "justify each step of the reasoning"
        )
        self.assertNotEqual(result.level, Complexity.SIMPLE)

    def test_reasons_are_reported(self):
        result = classify("Explain why the sky is blue in detail please")
        self.assertTrue(result.reasons)

    def test_score_is_bounded(self):
        prompt = " ".join(["explain compare design evaluate python code"] * 60)
        result = classify(prompt)
        self.assertLessEqual(result.score, 100)
        self.assertLessEqual(result.difficulty, 1.0)

    def test_empty_prompt_rejected(self):
        with self.assertRaises(ValueError):
            classify("   ")

    def test_deterministic(self):
        prompt = "Compare two caching strategies and evaluate the trade-offs"
        self.assertEqual(classify(prompt), classify(prompt))


if __name__ == "__main__":
    unittest.main()
