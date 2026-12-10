
import pandas as pd
import re
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# Handle repeated letters
def normalize_repeated_letters(text):
    return re.sub(r"([a-zA-Z])\1{2,}", r"\1\1", str(text))

# Load existing model
saved = joblib.load("sentiment_model.pkl")

vectorizer = saved["vectorizer"]
model = saved["model"]

# Load new comments
df = pd.read_csv("new_comments.csv")

# Create tracking columns
for column, default in {
    "sentiment": "",
    "confidence": "",
    "processed": False,
    "trained": False
}.items():
    if column not in df.columns:
        df[column] = default

df["sentiment"] = df["sentiment"].astype("string").fillna("")
df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce")
df["processed"] = df["processed"].astype(str).str.lower().eq("true")
df["trained"] = df["trained"].astype(str).str.lower().eq("true")

# Find newly labelled comments
ready = (
    df["sentiment"].isin(["Positive", "Neutral", "Negative"])
    & ~df["trained"]
)

# Learn from new labelled comments
if ready.any():

    X = vectorizer.transform(
        df.loc[ready, "message"].fillna("").apply(normalize_repeated_letters)
    )

    model.partial_fit(
        X,
        df.loc[ready, "sentiment"]
    )

    df.loc[ready, "trained"] = True

    print("Trained on", ready.sum(), "new comments.")

else:
    print("No new labelled comments to train.")

# Predict new comments
new = (
    ~df["processed"]
    & df["sentiment"].eq("")
    & df["message"].notna()
    & df["message"].astype(str).str.strip().ne("")
    & ~df["message"].astype(str).str.fullmatch(r"@\S+")
)

if new.any():

    X = vectorizer.transform(
        df.loc[new, "message"].apply(normalize_repeated_letters)
    )

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)
    confidence = probabilities.max(axis=1)

    for i, prediction, score in zip(
        df.index[new], predictions, confidence
    ):
        df.loc[i, "confidence"] = round(score * 100, 2)

        if score >= 0.95:
            df.loc[i, "sentiment"] = prediction

        df.loc[i, "processed"] = True

    print("Processed", new.sum(), "new comments.")

# Load original dataset
original = pd.read_csv("comments_tagged_10k.csv")

X = original["message"].fillna("").apply(normalize_repeated_letters)
y = original["sentiment"]

# Recreate the exact same 80:20 split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=10000000,
    stratify=y
)

# Test updated model
X_test_tfidf = vectorizer.transform(X_test)

predictions = model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, predictions) * 100

print("================")
print("Updated Accuracy:", f"{accuracy:.2f}%")
print("================")

print("Classification Report:\n",
      classification_report(y_test, predictions))

# Save updated data and model
df.to_csv("new_comments.csv", index=False)

joblib.dump(
    {"vectorizer": vectorizer, "model": model},
    "sentiment_model.pkl"
)

print("Incremental update complete.")
