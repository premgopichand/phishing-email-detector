import unittest
from src.preprocessor import clean_text
from src.phishing_detector import PhishingDetector


class TestPhishingDetection(unittest.TestCase):

    def test_clean_text(self):
        text = "Hello, Visit http://example.com for more info!"
        cleaned = clean_text(text)
        # Check that URLs are removed and text is lowercased
        self.assertNotIn("http", cleaned)
        self.assertEqual(cleaned, "hello visit info")

    def test_clean_text_removes_urls_and_numbers(self):
        cleaned = clean_text("Win $1000 now at http://scam.example.com !!!")
        self.assertNotIn("http", cleaned)
        self.assertNotIn("1000", cleaned)
        self.assertNotIn("$", cleaned)

    def test_clean_text_handles_empty_and_non_string(self):
        self.assertEqual(clean_text(""), "")
        # NaN values from pandas come through as floats
        self.assertIsInstance(clean_text(float("nan")), str)

    def test_detector_prediction(self):
        # This test assumes that the model has been trained and saved.
        detector = PhishingDetector()
        phishing_email = "Urgent! Your account has been compromised. Please update your password immediately."
        result = detector.predict(phishing_email)
        # The prediction should be either "Phishing Email" or "Safe Email"
        self.assertIn(result, ["Phishing Email", "Safe Email"])

    def test_analyze_returns_confidence_and_terms(self):
        detector = PhishingDetector()
        result = detector.analyze("Congratulations! You won a free prize, click here to claim it now.")
        self.assertIn(result["label"], ["Phishing Email", "Safe Email"])
        self.assertGreaterEqual(result["confidence"], 0.5)
        self.assertLessEqual(result["confidence"], 1.0)
        # The two class probabilities should add up to 1
        total = sum(result["probabilities"].values())
        self.assertAlmostEqual(total, 1.0, places=6)
        self.assertIsInstance(result["top_terms"], list)
        self.assertTrue(len(result["top_terms"]) > 0)

    def test_analyze_confidence_matches_predicted_label(self):
        detector = PhishingDetector()
        result = detector.analyze("Hi, here are the meeting notes from today. See you tomorrow.")
        self.assertEqual(result["confidence"], result["probabilities"][result["label"]])


if __name__ == "__main__":
    unittest.main()
