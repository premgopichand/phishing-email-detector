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

    def test_detector_prediction(self):
        # This test assumes that the model has been trained and saved.
        detector = PhishingDetector()
        phishing_email = "Urgent! Your account has been compromised. Please update your password immediately."
        result = detector.predict(phishing_email)
        # The prediction should be either "Phishing Email" or "Safe Email"
        self.assertIn(result, ["Phishing Email", "Safe Email"])


if __name__ == "__main__":
    unittest.main()
