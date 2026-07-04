from pathlib import Path

import joblib

from src.preprocessor import clean_text

# Resolve the model relative to the project root so the app works
# no matter where it is cloned or which directory it is launched from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "phishing_pipeline_unique.pkl"


class PhishingDetector:
    """Loads the trained TF-IDF vectorizer + Random Forest classifier
    and exposes prediction helpers used by the web app, the API and tests."""

    def __init__(self, model_path=DEFAULT_MODEL_PATH):
        self.vectorizer, self.clf = joblib.load(model_path)

    def _vectorize(self, email_text):
        cleaned = clean_text(email_text)
        return self.vectorizer.transform([cleaned])

    def predict(self, email_text):
        """Return the predicted label: 'Phishing Email' or 'Safe Email'."""
        return self.clf.predict(self._vectorize(email_text))[0]

    def analyze(self, email_text, top_n_terms=6):
        """Full analysis: label, confidence, per-class probabilities and the
        terms in this email that most influenced the classifier."""
        vect = self._vectorize(email_text)
        probabilities = self.clf.predict_proba(vect)[0]
        classes = self.clf.classes_
        best = probabilities.argmax()
        return {
            "label": str(classes[best]),
            "confidence": float(probabilities[best]),
            "probabilities": {
                str(cls): float(p) for cls, p in zip(classes, probabilities)
            },
            "top_terms": self._top_terms(vect, top_n_terms),
        }

    def _top_terms(self, vect, top_n):
        """Rank the words present in the email by TF-IDF weight x the
        Random Forest's global feature importance for that word."""
        feature_names = self.vectorizer.get_feature_names_out()
        importances = self.clf.feature_importances_
        scores = {}
        for i in vect.nonzero()[1]:
            score = float(vect[0, i]) * float(importances[i])
            if score > 0:
                scores[str(feature_names[i])] = score
        return sorted(scores, key=scores.get, reverse=True)[:top_n]


if __name__ == "__main__":
    detector = PhishingDetector()
    sample_email = "Congratulations! You've won a free vacation. Click here to claim your prize."
    print(detector.analyze(sample_email))
