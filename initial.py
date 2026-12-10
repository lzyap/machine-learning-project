
import pandas as pd
import re
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, classification_report

# Handle repeated letters
def normalize_repeated_letters(text):
    return re.sub(r"([a-zA-Z])\1{2,}", r"\1\1", str(text))

# Load dataset
df = pd.read_csv("comments_tagged_10k.csv")

X = df["message"].fillna("").apply(normalize_repeated_letters)
y = df["sentiment"]

# Split training and testing data (80:20)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=10000000,
    stratify=y
)

# Convert text into numbers
vectorizer = TfidfVectorizer(
    token_pattern=r"(?u)\b\w+\b|[^\w\s]",
    ngram_range=(1, 2)
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Training
model = SGDClassifier(
    loss="log_loss",
    learning_rate="optimal",
    class_weight={
        "Negative": 1.2,
        "Neutral": 0.8,
        "Positive": 1.0
    },
    max_iter=1000,
    random_state=42
)

model.fit(X_train_tfidf, y_train)

# Testing
predictions = model.predict(X_test_tfidf)
accuracy = accuracy_score(y_test, predictions) * 100

print("================")
print("Initial Accuracy:", f"{accuracy:.2f}%")
print("================")

print("Classification Report:\n",
      classification_report(y_test, predictions))

# Save model and vectorizer
joblib.dump(
    {"vectorizer": vectorizer, "model": model},
    "sentiment_model.pkl"
)

print("Initial training complete.")
