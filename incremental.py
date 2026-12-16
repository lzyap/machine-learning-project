import re
import joblib
import pandas as pd
from sqlalchemy import text
from sklearn.metrics import accuracy_score
from db import engine


def clean(text):
    return re.sub(r"([a-zA-Z])\1{2,}", r"\1\1", str(text))


def run_incremental(df):
    pipe = joblib.load("sentiment_model.pkl")
    vec = pipe.named_steps["encoder"]
    clf = pipe.named_steps["sgdclassifier"]

    # 1. add the new upload to MySQL, skipping cids already in the table
    df = df.rename(columns={"message": "comment"})
    if "sentiment" not in df.columns:
        df["sentiment"] = None  # unlabeled upload
    df = df[["cid", "pid", "comment", "sentiment"]].dropna(subset=["comment"])
    df = df.drop_duplicates(subset="cid")

    existing = pd.read_sql("SELECT cid FROM comments", engine)["cid"]
    df = df[~df["cid"].isin(existing)]

    df = df.assign(trained=0, is_test=0, source="incremental")
    if not df.empty:
        df.to_sql("comments", engine, if_exists="append", index=False)

    # 2. train on labeled comments that haven't been trained on yet
    ready = pd.read_sql(
        "SELECT cid, `comment`, sentiment FROM comments "
        "WHERE sentiment IN ('Positive','Neutral','Negative') AND trained = 0 AND is_test = 0",
        engine,
    )
    if not ready.empty:
        clf.partial_fit(
            vec.transform(ready["comment"].apply(clean)),
            ready["sentiment"],
            classes=clf.classes_,
        )
        with engine.begin() as conn:
            for cid in ready["cid"]:
                conn.execute(text("UPDATE comments SET trained = 1 WHERE cid = :cid"), {"cid": int(cid)})

    # 3. accuracy on the held-out test rows
    test = pd.read_sql("SELECT `comment`, sentiment FROM comments WHERE is_test = 1", engine)
    acc = accuracy_score(test["sentiment"], pipe.predict(test["comment"].apply(clean))) * 100

    joblib.dump(pipe, "sentiment_model.pkl")

    return {"rows": len(df), "trained_on": len(ready), "accuracy": acc}