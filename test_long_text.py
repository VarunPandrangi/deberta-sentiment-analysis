import unittest

from app import DEFAULT_MODEL, clean_text, load_model, predict, predict_many, window_weights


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

    def test_shared_context_counts_once_per_input(self):
        lengths = [126, 126, 25, 15, 126, 30]
        weights = window_weights([0, 0, 0, 1, 2, 2], lengths)
        self.assertEqual(weights, [114, 102, 13, 15, 114, 18])

    def test_token_count_survives_batch_boundary(self):
        text = "a " * 940
        raw = self.tokenizer(clean_text(text), add_special_tokens=False)["input_ids"]
        scores, _, usage = predict(text, self.tokenizer, self.model)
        self.assertIn(f"{len(raw)} text tokens", usage)
        self.assertAlmostEqual(sum(scores.values()), 1., places=5)

    def test_short_review_matches_direct_model(self):
        import torch
        sample = "A wonderful evening."
        tokens = self.tokenizer(sample, return_tensors="pt")
        with torch.inference_mode():
            expected = self.model(**tokens).logits.softmax(-1)[0, 1].item()
        self.assertAlmostEqual(predict(sample, self.tokenizer, self.model)[0]["Positive"], expected, places=5)

    def test_limit_applies_to_cli_too(self):
        scores, _, message = predict("a" * 2001, self.tokenizer, self.model)
        self.assertFalse(scores)
        self.assertIn("2,000", message)
