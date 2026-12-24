import unittest

from benchmarks.evaluators.multitq_verifier import verify_answer


class MultiTQEmptyTest(unittest.TestCase):
    def test_punctuation_cannot_match_arbitrary_entities(self):
        for prediction in ("...", "The answer is ???", "___"):
            with self.subTest(prediction=prediction):
                self.assertFalse(verify_answer(prediction, ["Paris"])[0])

    def test_unusable_gold_cannot_turn_a_miss_into_a_hit(self):
        self.assertFalse(verify_answer("London", ["", "Paris"])[0])
        self.assertTrue(verify_answer("Paris", ["", "Paris"])[0])
