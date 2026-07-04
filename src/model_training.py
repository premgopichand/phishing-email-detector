import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Import your local modules
from src.data_loader import load_data
from src.preprocessor import clean_text
from src.feature_extraction import fit_vectorizer

def train_model():
    # 1. Load the dataset
    data = load_data()  # This should read "Phishing_Email.csv"

    # 2. Debug: Print columns to verify correctness (optional)
    print("Columns in dataset:", data.columns)

    # 3. Ensure required columns exist
    if 'Email Text' not in data.columns or 'Email Type' not in data.columns:
        raise ValueError("Dataset must contain 'Email Text' and 'Email Type' columns.")

    # 4. Remove rows with NaN in the required columns (or handle them differently)
    data.dropna(subset=['Email Text', 'Email Type'], inplace=True)

    # 5. Preprocess the email text
    data['cleaned_text'] = data['Email Text'].apply(clean_text)

    # 6. Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        data['cleaned_text'],
        data['Email Type'],
        test_size=0.2,
        random_state=42
    )

    # 7. Feature extraction using TF-IDF
    vectorizer = fit_vectorizer(X_train)
    X_train_vect = vectorizer.transform(X_train)
    X_test_vect = vectorizer.transform(X_test)

    # 8. Train a Random Forest classifier
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train_vect, y_train)

    # 9. Evaluate the model on the test set
    #    Using "Phishing Email" as the positive label
    y_pred = clf.predict(X_test_vect)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, pos_label="Phishing Email", average='binary')
    rec = recall_score(y_test, y_pred, pos_label="Phishing Email", average='binary')
    f1 = f1_score(y_test, y_pred, pos_label="Phishing Email", average='binary')

    print("Model Evaluation Metrics:")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-Score:  {f1:.4f}")

    # 10. Save the model pipeline (vectorizer + classifier) relative to the project root
    from pathlib import Path
    models_dir = Path(__file__).resolve().parent.parent / "models"
    models_dir.mkdir(exist_ok=True)
    model_path = models_dir / "phishing_pipeline_unique.pkl"
    joblib.dump((vectorizer, clf), model_path)
    print(f"Model and vectorizer saved to {model_path}")


if __name__ == "__main__":
    train_model()
