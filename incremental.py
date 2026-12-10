import re
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


def clean(text):
    return re.sub(r"([a-zA-Z])\1{2,}", r"\1\1", str(text))


pipe = joblib.load("sentiment_model.pkl")
vec = pipe.named_steps["tfidfvectorizer"]
clf = pipe.named_steps["sgdclassifier"]

df = pd.read_csv("new_comments.csv")
for col, val in {"sentiment": "", "confidence": np.nan, "processed": False, "trained": False}.items():
    if col not in df.columns:
        df[col] = val

df["sentiment"] = df["sentiment"].fillna("").astype(str)
df["processed"] = df["processed"].astype(str).str.lower().eq("true")
df["trained"] = df["trained"].astype(str).str.lower().eq("true")

# train only on newly labeled comments
ready = df["sentiment"].isin(["Positive", "Neutral", "Negative"]) & ~df["trained"]
if ready.any():
    # partial_fit updates weights on only the new comments without retraining on all data
    clf.partial_fit(
        vec.transform(df.loc[ready, "message"].fillna("").apply(clean)),
        df.loc[ready, "sentiment"],
        classes=clf.classes_,
    )
    df.loc[ready, "trained"] = True
    print(f"Trained on {ready.sum()} comments.")

# predict unlabeled comments and auto-label if > 95% confidence
new = ~df["processed"] & df["sentiment"].eq("") & df["message"].notna()
if new.any():
    X_new = vec.transform(df.loc[new, "message"].fillna("").apply(clean))
    probs = clf.predict_proba(X_new)
    scores = probs.max(axis=1)
    preds = clf.classes_[probs.argmax(axis=1)]

    high_conf = scores >= 0.95
    df.loc[new, "confidence"] = np.round(scores * 100, 2)
    df.loc[new, "processed"] = True
    df.loc[df.index[new][high_conf], "sentiment"] = preds[high_conf]
    print(f"Processed {new.sum()} comments; auto-labeled {high_conf.sum()}.")

# check accuracy on the original 80:20 test split
orig = pd.read_csv("comments_tagged_10k.csv")
X_orig = orig["message"].fillna("").apply(clean)
_, X_test, _, y_test = train_test_split(
    X_orig, orig["sentiment"], test_size=0.2, random_state=10000000, stratify=orig["sentiment"]
)
acc = accuracy_score(y_test, pipe.predict(X_test)) * 100
print(f"Updated Accuracy: {acc:.2f}%")

df.to_csv("new_comments.csv", index=False)
joblib.dump(pipe, "sentiment_model.pkl")