import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download NLTK resources only if they are missing, so the app
# starts fast and works offline once set up.
def _ensure_nltk_resources():
    resources = [
        ("stopwords", "corpora/stopwords"),
        ("wordnet", "corpora/wordnet"),
        ("omw-1.4", "corpora/omw-1.4"),
    ]
    for name, path in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name, quiet=True)

_ensure_nltk_resources()

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):

    # 1. Convert non-string types to string to avoid 'float' errors
    if not isinstance(text, str):
        text = str(text)

    # 2. Lowercase the text
    text = text.lower()

    # 3. Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)

    # 4. Remove email addresses
    text = re.sub(r'\S+@\S+', '', text)

    # 5. Remove special characters and numbers
    text = re.sub(r'[^a-zA-Z\s]', '', text)

    # 6. Tokenize text into words
    words = text.split()

    # 7. Remove stopwords and lemmatize
    words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]

    return " ".join(words)

if __name__ == "__main__":
    sample = "Hello! Visit http://example.com for more info or email me@example.com."
    print("Original:", sample)
    print("Cleaned:", clean_text(sample))
