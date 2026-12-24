import json
import unittest
from unittest.mock import Mock

from romem.rerank import DSPyFilter


class FactRerankTest(unittest.TestCase):
    def test_repeated_selection_does_not_displace_another_fact(self):
        first = ("Ada", "visited", "London")
        second = ("Ada", "visited", "Paris")
        reranker = DSPyFilter.__new__(DSPyFilter)
        response = json.dumps({"fact": [second, second, first]})
        reranker.llm_call = Mock(return_value=f"[[ ## fact_after_filter ## ]]\n{response}")
        indices, facts, _ = reranker.rerank("Where?", [first, second], [11, 42], 2)
        self.assertEqual(indices, [42, 11])
        self.assertEqual(facts, [second, first])

    def test_empty_candidates_skip_model(self):
        reranker = DSPyFilter.__new__(DSPyFilter)
        reranker.llm_call = Mock(return_value="")
        indices, facts, _ = reranker.rerank("Where?", [], [])
        self.assertEqual((indices, facts), ([], []))
        reranker.llm_call.assert_not_called()
