import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from src.data_loader import load_data
from src.preprocessor import clean_text

def evaluate_model(vectorizer, clf, texts, labels):

    # Clean each text using the preprocessor
    cleaned_texts = [clean_text(text) for text in texts]
    # Transform the cleaned texts using the loaded vectorizer
    X_vect = vectorizer.transform(cleaned_texts)
    # Get predictions from the classifier
    y_pred = clf.predict(X_vect)

    acc = accuracy_score(labels, y_pred)
    prec = precision_score(labels, y_pred, pos_label="Phishing Email", average='binary')
    rec = recall_score(labels, y_pred, pos_label="Phishing Email", average='binary')
    f1 = f1_score(labels, y_pred, pos_label="Phishing Email", average='binary')

    return acc, prec, rec, f1


def _load_pipeline():
    from pathlib import Path
    model_path = Path(__file__).resolve().parent.parent / "models" / "phishing_pipeline_unique.pkl"
    return joblib.load(model_path)


def evaluate_on_csv(csv_path):
    """Evaluate the saved model on any CSV with 'Email Text' / 'Email Type' columns."""
    vectorizer, clf = _load_pipeline()
    data = pd.read_csv(csv_path)
    if 'Email Text' not in data.columns or 'Email Type' not in data.columns:
        raise ValueError("CSV must contain 'Email Text' and 'Email Type' columns.")
    data.dropna(subset=['Email Text', 'Email Type'], inplace=True)

    acc, prec, rec, f1 = evaluate_model(
        vectorizer, clf, data['Email Text'].tolist(), data['Email Type']
    )
    print(f"Evaluation on {csv_path} ({len(data)} emails):")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-score:  {f1:.4f}")
    return acc, prec, rec, f1


def print_evaluation_results():

    # Load the saved model pipeline from file
    vectorizer, clf = _load_pipeline()

    # Load the dataset
    data = load_data()

    # Verify that the required columns exist
    if 'Email Text' not in data.columns or 'Email Type' not in data.columns:
        raise ValueError("Dataset must contain 'Email Text' and 'Email Type' columns.")

    # Drop rows with missing values in the required columns
    data.dropna(subset=['Email Text', 'Email Type'], inplace=True)

    # Create the cleaned text column using the preprocessor
    data['cleaned_text'] = data['Email Text'].apply(clean_text)

    # Split the dataset into a training and testing set (we use only the test set here)
    _, X_test, _, y_test = train_test_split(
        data['cleaned_text'], data['Email Type'], test_size=0.2, random_state=42
    )

    # Evaluate the model on the test set
    acc, prec, rec, f1 = evaluate_model(vectorizer, clf, X_test, y_test)

    # Print the evaluation results with detailed explanations
    print("Evaluation Metrics:")
    print("--------------------")
    print(f"Accuracy:  {acc:.4f} - Measures overall correctness of the model.")
    print(
        f"Precision: {prec:.4f} - Evaluates the ratio of true positives to the sum of true positives and false positives (i.e., false alarms).")
    print(
        f"Recall:    {rec:.4f} - Evaluates the ratio of true positives to the sum of true positives and false negatives (i.e., missed phishing emails).")
    print(f"F1-score:  {f1:.4f} - Balances precision and recall to provide a single performance measure.")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        evaluate_on_csv(sys.argv[1])
    else:
        print_evaluation_results()
