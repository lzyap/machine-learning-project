import re
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline


def clean(text):
    return re.sub(r"([a-zA-Z])\1{2,}", r"\1\1", str(text))


df = pd.read_csv("comments_tagged_10k.csv")
X = df["message"].fillna("").apply(clean)
y = df["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=10000000, stratify=y
)

# make_pipeline bundles vectorizer + SGDClassifier into one object
pipe = make_pipeline(
    TfidfVectorizer(token_pattern=r"(?u)\b\w+\b|[^\w\s]", ngram_range=(1, 2)),
    SGDClassifier(
        loss="log_loss",
        class_weight={"Negative": 1.2, "Neutral": 0.8, "Positive": 1.0},
        random_state=42,
    ),
)
pipe.fit(X_train, y_train)

preds = pipe.predict(X_test)
print(f"Initial Accuracy: {accuracy_score(y_test, preds) * 100:.2f}%")
print(classification_report(y_test, preds))

joblib.dump(pipe, "sentiment_model.pkl")