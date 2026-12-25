"""Run with python -m unittest discover -s scripts -p test_quality_ab.py."""
import unittest

import quality_ab as qa


class PromptScores(unittest.TestCase):
    def parse(self, entry):
        choice = {"prompt_token_ids": [10, 33], "prompt_logprobs": [None, entry]}
        endpoint = qa.Endpoint("fixture", "http://localhost", None, "candidate")
        return qa.parse_text_response({"choices": [choice]}, endpoint, "example")[1]

    def test_score_actual_id_independent_of_rank(self):
        for entry in (
            -0.8,
            {"12": {"logprob": -0.25}, "33": {"logprob": -0.8}},
            {33: -0.8},
            [{"token_id": 12, "logprob": -0.25}, {"token_id": "33", "logprob": -0.8}],
            [{"12": -0.25}, {"33": -0.8}],
        ):
            with self.subTest(entry=entry):
                self.assertEqual(self.parse(entry), [None, -0.8])

    def test_reject_missing_ambiguous_or_invalid_score(self):
        for entry in (
            {"12": {"logprob": -0.25}}, {"token_id": 12, "logprob": -0.25},
            {"33": {"token_id": 12, "logprob": -0.25}}, [{"logprob": -0.8}],
            [-0.25, -0.8], [{"33": -0.25}, {"33": -0.8}], None, False,
            {"33": True}, float("nan"), float("inf"), 0.25,
        ):
            with self.subTest(entry=entry), self.assertRaises(qa.QualityABError):
                self.parse(entry)


if __name__ == "__main__":
    unittest.main()
