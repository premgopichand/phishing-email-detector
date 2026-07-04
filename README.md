# Phishing Email Detector

A Flask web app that classifies emails as phishing or safe. The model is a TF-IDF + Random Forest
pipeline (scikit-learn) trained on ~18,000 labeled emails.

On a held-out set of 536 emails (`data/Test_cases.csv`) it scores:

- Accuracy: 98.9%
- Precision: 97.8%
- Recall: 99.6%

## Setup

```
python -m venv venv
venv\Scripts\activate        (or source venv/bin/activate on Linux/Mac)
pip install -r requirements.txt
```

NLTK data (stopwords, wordnet) downloads automatically the first time you run it.

## Run the app

```
python -m app.app
```

Then open http://127.0.0.1:5000, paste an email and click Check Email. You get the prediction,
the probability for each class and the words that influenced the result.

There is also a small JSON API:

```
POST /api/predict
{"email_text": "..."}
```

## Retrain / evaluate

```
python -m src.model_training                        retrains and saves the model
python -m src.model_evaluation                      metrics on the test split
python -m src.model_evaluation data/Test_cases.csv  metrics on any labeled csv
```

## Tests

```
python -m unittest discover -s tests
```

## Project layout

```
app/     Flask app and the HTML template
src/     preprocessing, feature extraction, training, evaluation, detector
models/  saved model (vectorizer + classifier)
data/    training data and test cases
tests/   unit tests
```
