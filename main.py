import pandas as pd
import re

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report

# Handle repeated letters
def normalize_repeated_letters(text):
    return re.sub(r"([a-zA-Z])\1{2,}", r"\1\1", text) 

df = pd.read_csv("comments_tagged_10k.csv")
X = df["message"].fillna("").apply(normalize_repeated_letters)
y = df["sentiment"]

# training and testing split 80:20, stratify to keep ratio of sentiments the same for training and testing.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=10000000, stratify=y
)

# convert text into numbers
vectorizer = TfidfVectorizer(
    token_pattern=r"(?u)\b\w+\b|[^\w\s]", # emoji handling
    ngram_range=(1, 2) # captures unigram and bigram to help capture context like "not good"
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# training
model = LogisticRegression(
    class_weight={
        "Negative": 1.2,
        "Neutral": 0.8,
        "Positive": 1.0
    },
    max_iter=1000
)
model.fit(X_train_tfidf, y_train)

# testing
predictions = model.predict(X_test_tfidf)
accuracy = accuracy_score(y_test, predictions) * 100

print("================" \
    "\nAccuracy:", f"{accuracy:.2f}%",
    "\n================")

print("Classification Report:\n", 
    classification_report(y_test, predictions))
