import os
import time
from datetime import datetime
from glob import glob
import joblib
import numpy as np
import pandas as pd
from sqlalchemy import text
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from db import engine
from encoder import Encoder, TwoModels, clean

PARTS = 50  # the train rows are read in 50 random parts, about 185,000 rows each
NET_PARTS = 5  # only the first 5 parts (about 930,000 rows) are encoded for the neural net, encoding is the slow part
BATCH = 10000
EXTRA_PASSES = 5  # the neural net sees the encoded rows this many more times
TOTAL_TRAIN = 9_262_330  # train rows that aren't blank, only used for the progress in the log
CLASSES = ["Negative", "Neutral", "Positive"]


def log(line):
    line = f"{datetime.now():%Y-%m-%d %H:%M} | {line}"
    print(line)
    with open("train_log.txt", "a") as f:
        f.write(line + "\n")


def save():
    joblib.dump(model, "current_model.tmp")  # a temp name first, so a crash can't leave a half-written model
    os.replace("current_model.tmp", "current_model.pkl")


# 112,288 test comments, never trained on. Picked and encoded once, then the same ones are used in every run
if os.path.exists("test_vectors.npy"):
    ev, Xev = pd.read_pickle("test_comments.pkl"), np.load("test_vectors.npy")
else:
    ev = pd.read_sql(
        text("SELECT cid, message, sentiment FROM page_post_comments "
             "WHERE is_test = 1 AND CRC32(CONCAT(cid, 'eval')) % 100 BETWEEN 7 AND 12"),
        engine,
    )
    ev = ev[ev["message"].str.strip() != ""].reset_index(drop=True)
    log(f"encoding {len(ev):,} test comments (about 50 minutes)")
    Xev = Encoder().transform(ev["message"].apply(clean))
    ev.to_pickle("test_comments.pkl")
    np.save("test_vectors.npy", Xev)


def accuracy():
    # same as model.predict, but uses the saved test vectors so nothing is encoded again
    probs = net.predict_proba(Xev) + letters.predict_proba(ev["message"].apply(clean))
    return (model.classes_[probs.argmax(axis=1)] == ev["sentiment"].to_numpy()).mean() * 100


def train_net(path):
    d = np.load(path)
    net.partial_fit(d["X"].astype(np.float32), d["y"], classes=CLASSES)


# start a new run, or continue from current_model.pkl
if os.path.exists("current_model.pkl"):
    model = joblib.load("current_model.pkl")
    log(f"RESUMING after step {model.step} of {PARTS + EXTRA_PASSES}")
else:
    model = TwoModels(
        make_pipeline(Encoder(), MLPClassifier((256,), batch_size=512, random_state=0)),
        # chunks of 1-4 letters or emojis, each hashed into a fixed slot, so new slang works and memory never grows
        make_pipeline(
            HashingVectorizer(analyzer="char_wb", ngram_range=(1, 4), n_features=2**20, alternate_sign=False, binary=True),
            SGDClassifier(loss="log_loss", alpha=0.000001, random_state=0),
        ),
    )
    model.step = model.trained = 0
    log("STARTING a new run")
net, letters = model.sides[0][-1], model.sides[1]
os.makedirs("vectors", exist_ok=True)
speed = 40  # comments/sec, only measured on batches that get encoded, the rest take seconds

for part in range(model.step, PARTS):
    df = pd.read_sql(
        text("SELECT message, sentiment FROM page_post_comments "
             "WHERE (is_test = 0 OR CRC32(CONCAT(cid, 'eval')) % 100 NOT BETWEEN 7 AND 12) "  # everything except the test rows
             "AND CRC32(CONCAT(cid, 'part')) % :n = :p"),
        engine,
        params={"n": PARTS, "p": part},
    )
    df = df[df["message"].str.strip() != ""].sample(frac=1, random_state=0)
    for i in range(0, len(df), BATCH):
        t = time.time()
        rows = df[i:i + BATCH]
        comments = rows["message"].apply(clean)
        letters[-1].partial_fit(letters[0].transform(comments), rows["sentiment"], classes=CLASSES)

        note = "letters only"
        if part < NET_PARTS:
            path = f"vectors/{part:02d}_{i:06d}.npz"
            note = "already encoded"
            if not os.path.exists(path):  # encoded comments are kept, so stopping or retraining never encodes them twice
                np.savez("vectors/tmp.npz", X=Encoder().transform(comments).astype(np.float16), y=rows["sentiment"].to_numpy(str))
                os.replace("vectors/tmp.npz", path)
                speed = len(rows) / (time.time() - t)
                note = f"{speed:.0f} comments/sec"
            train_net(path)

        model.trained += len(rows)
        hours_left = max(TOTAL_TRAIN * NET_PARTS / PARTS - model.trained, 0) / speed / 3600 + (PARTS - part) / 60  # + a minute per part
        line = (f"part {part + 1} of {PARTS} | {note} "
                f"| {model.trained:,} of {TOTAL_TRAIN:,} trained | about {hours_left:.1f} hours left")
        if i + BATCH >= len(df):
            line += f" | accuracy now {accuracy():.2f}%"
        log(line)
    model.step += 1
    save()

while model.step < PARTS + EXTRA_PASSES:
    files = sorted(glob("vectors/[0-9]*.npz"))
    for k in np.random.default_rng(model.step).permutation(len(files)):
        train_net(files[k])
    model.step += 1
    save()
    log(f"extra pass {model.step - PARTS} of {EXTRA_PASSES} | accuracy {accuracy():.2f}%")

log(f"DONE | trained on {model.trained:,} | accuracy {accuracy():.2f}% on {len(ev):,} test comments")
