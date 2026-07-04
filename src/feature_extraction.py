from sklearn.feature_extraction.text import TfidfVectorizer

def create_vectorizer():

    vectorizer = TfidfVectorizer(max_features=5000)
    return vectorizer

def fit_vectorizer(text_data):

    vectorizer = TfidfVectorizer(max_features=5000)
    vectorizer.fit(text_data)
    return vectorizer

def vectorize_text(vectorizer, text_data):

    return vectorizer.transform(text_data)

if __name__ == "__main__":
    sample_texts = ["this is a test", "another test email"]
    vec = fit_vectorizer(sample_texts)
    features = vectorize_text(vec, sample_texts)
    print(features.toarray())
