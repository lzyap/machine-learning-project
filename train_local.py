import json
import os
import time
from datetime import datetime
import joblib
import numpy as np
import pandas as pd
from sqlalchemy import text
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import make_pipeline
from db import engine
from encoder import Encoder
from initial import clean

BATCH = 10000
MAX_ROWS = None  # None = all train rows. For a short test run use 50000
EVAL_EVERY = 10  # check the accuracy every 10 batches
TOTAL_TRAIN = 7_964_874  # rows with is_test = 0, only used for the "hours left" estimate
CLASSES = ["Negative", "Neutral", "Positive"]


def log(line):
    line = f"{datetime.now():%Y-%m-%d %H:%M} | {line}"
    print(line)
    with open("train_log.txt", "a") as f:
        f.write(line + "\n")


def save():
    # model first, then checkpoint, each under a temp name, so a crash can't leave a half-written file
    joblib.dump(pipe, "local_model.tmp")
    os.replace("local_model.tmp", "local_model.pkl")
    with open("train_checkpoint.tmp", "w") as f:
        json.dump(cp, f)
    os.replace("train_checkpoint.tmp", "train_checkpoint.json")


# a fixed set of about 20,000 test rows (1% of the table), encoded once and used to check the accuracy
ev = pd.read_sql(
    text("SELECT cid, message, sentiment FROM page_post_comments "
         "WHERE is_test = 1 AND CRC32(CONCAT(cid, 'eval')) % 100 = 7 ORDER BY cid"),
    engine,
)
ev = ev[ev["message"].str.strip() != ""].reset_index(drop=True)
if os.path.exists("eval_vectors.npy"):
    Xev = np.load("eval_vectors.npy")
else:
    log(f"encoding {len(ev):,} evaluation comments (about 10 minutes, only the first time)")
    Xev = Encoder().transform(ev["message"].apply(clean))
    np.save("eval_vectors.npy", Xev)
assert len(Xev) == len(ev), "eval_vectors.npy doesn't match the database, delete it and rerun"


def accuracy():
    return (pipe[-1].predict(Xev) == ev["sentiment"].to_numpy()).mean() * 100


# start a new run, or continue from the checkpoint
if os.path.exists("train_checkpoint.json"):
    with open("train_checkpoint.json") as f:
        cp = json.load(f)
    pipe = joblib.load("local_model.pkl")
    log(f"RESUMING after batch {cp['batch']}")
else:
    cp = {"last_cid": "", "batch": 0, "trained": 0}
    # settings found with tune.py (weights are from the label counts of the whole table)
    pipe = make_pipeline(
        Encoder(),
        SGDClassifier(
            loss="log_loss",
            alpha=0.0001,
            class_weight={"Negative": 1.53, "Neutral": 0.86, "Positive": 0.84},
            average=True,
            random_state=42,
        ),
    )
    log("STARTING a new run")

start, done_now = time.time(), 0
while True:
    t = time.time()
    df = pd.read_sql(
        text("SELECT cid, message, sentiment FROM page_post_comments "
             f"WHERE is_test = 0 AND cid > :c ORDER BY cid LIMIT {BATCH}"),
        engine,
        params={"c": cp["last_cid"]},
    )
    if df.empty:
        break
    rows = df[df["message"].str.strip() != ""]
    if len(rows):
        pipe[-1].partial_fit(pipe[0].transform(rows["message"].apply(clean)), rows["sentiment"], classes=CLASSES)

    cp["last_cid"] = df["cid"].iloc[-1]
    cp["batch"] += 1
    cp["trained"] += len(rows)
    done_now += len(rows)
    save()

    hours_left = max(TOTAL_TRAIN - cp["trained"], 0) * (time.time() - start) / max(done_now, 1) / 3600
    line = (f"batch {cp['batch']} | {len(rows)} rows | {len(rows) / (time.time() - t):.0f} comments/sec "
            f"| {cp['trained']:,} of {TOTAL_TRAIN:,} trained | about {hours_left:.1f} hours left")
    if cp["batch"] % EVAL_EVERY == 0:
        line += f" | accuracy now {accuracy():.2f}%"
    log(line)

    if len(df) < BATCH or (MAX_ROWS and cp["trained"] >= MAX_ROWS):
        break

log(f"DONE | trained on {cp['trained']:,} | accuracy {accuracy():.2f}% on {len(ev):,} test comments")