import unittest

from app import DEFAULT_MODEL, load_model, predict, predict_many


class LongTextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer, cls.model = load_model(DEFAULT_MODEL)

    def test_overflow_and_empty_text_do_not_change_second_input(self):
        short = "That was a complete waste of my money and time."
        pair = predict_many(["I absolutely loved this. " * 50, short, "https://example.com"], self.tokenizer, self.model)
        self.assertIn("segments", pair[0][2])
        self.assertAlmostEqual(sum(pair[0][0].values()), 1, places=5)
        self.assertFalse(pair[2][0])
        alone = predict(short, self.tokenizer, self.model)
        self.assertAlmostEqual(pair[1][0]["Negative"], alone[0]["Negative"], places=4)

    def test_limit_applies_to_cli_too(self):
        scores, _, message = predict("a" * 2001, self.tokenizer, self.model)
        self.assertFalse(scores)
        self.assertIn("2,000", message)
