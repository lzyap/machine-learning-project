import pandas as pd
import re

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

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

# training
model = LogisticRegression()
model.fit(X_train_tfidf, y_train)


unlabeled_df = pd.read_csv("comments_untagged_10k.csv")

unlabeled_text = (
    unlabeled_df["message"]
    .fillna("")
    .astype(str)
    .apply(normalize_repeated_letters)
)

# Predict
unlabeled_tfidf = vectorizer.transform(unlabeled_text)

predictions = model.predict(unlabeled_tfidf)
probabilities = model.predict_proba(unlabeled_tfidf)

confidence = probabilities.max(axis=1)

# Print predictions with 95% confidence or higher
count = 0

for comment, sentiment, conf in zip(
    unlabeled_df["message"].fillna(""),
    predictions,
    confidence
):
    if conf >= 0.95:
        print(f"\nComment: {comment}")
        print(f"Sentiment: {sentiment}")
        print(f"Confidence: {conf:.2%}")
        print("-" * 50)
        count += 1

print("Total comments:", len(unlabeled_df))
print("Above 95% confidence:", count)
print("Below 95% confidence:", len(unlabeled_df) - count)