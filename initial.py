import re
import joblib
import pandas as pd
from sqlalchemy import text
from encoder import Encoder
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from db import engine


def clean(text):
    return re.sub(r"([a-zA-Z])\1{2,}", r"\1\1", str(text))


def run_initial(df):
    df = df.rename(columns={"message": "comment"})
    df = df[["cid", "pid", "comment", "sentiment"]].dropna(subset=["comment", "sentiment"])
    df = df.drop_duplicates(subset="cid")

    train, test = train_test_split(
        df, test_size=0.2, random_state=10000000, stratify=df["sentiment"]
    )

    pipe = make_pipeline(
        Encoder(),
        SGDClassifier(
            loss="log_loss",
            alpha=0.000001,
            class_weight={"Negative": 1.2, "Neutral": 0.8, "Positive": 1.0},
            random_state=42,
        ),
    )
    pipe.fit(train["comment"].apply(clean), train["sentiment"])

    preds = pipe.predict(test["comment"].apply(clean))
    acc = accuracy_score(test["sentiment"], preds) * 100

    train = train.assign(trained=1, is_test=0, source="initial")
    test = test.assign(trained=0, is_test=1, source="initial")

    # wipe the old data only now, after training worked, so a bad CSV can't erase everything
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE TABLE comments"))
    pd.concat([train, test]).to_sql("comments", engine, if_exists="append", index=False)

    joblib.dump(pipe, "sentiment_model.pkl")
    joblib.dump(pipe, "initial_model.pkl")  # backup used by the incremental reset

    return {"rows": len(df), "trained_on": len(train), "test_rows": len(test), "accuracy": acc}