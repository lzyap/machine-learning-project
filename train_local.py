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
BATCH = 10000
EXTRA_PASSES = 5  # the neural net sees all the encoded rows this many more times
TOTAL_TRAIN = 9_262_330  # train rows that aren't blank, only used for the "hours left" estimate
CLASSES = ["Negative", "Neutral", "Positive"]


def log(line):
    line = f"{datetime.now():%Y-%m-%d %H:%M} | {line}"
    print(line)
    with open("train_log.txt", "a") as f:
        f.write(line + "\n")


def save():
    joblib.dump(model, "local_model.tmp")  # a temp name first, so a crash can't leave a half-written model
    os.replace("local_model.tmp", "local_model.pkl")


# a fixed set of about 112,000 test rows, never trained on, encoded once and used to check the accuracy
ev = pd.read_sql(
    text("SELECT cid, message, sentiment FROM page_post_comments "
         "WHERE is_test = 1 AND CRC32(CONCAT(cid, 'eval')) % 100 BETWEEN 7 AND 12 ORDER BY cid"),
    engine,
)
ev = ev[ev["message"].str.strip() != ""].reset_index(drop=True)
if os.path.exists("test_vectors.npy"):
    Xev = np.load("test_vectors.npy")
else:
    log(f"encoding {len(ev):,} test comments (about 50 minutes, only the first time)")
    Xev = Encoder().transform(ev["message"].apply(clean))
    np.save("test_vectors.npy", Xev)
assert len(Xev) == len(ev), "test_vectors.npy doesn't match the database, delete it and rerun"


def accuracy():
    # same as model.predict, but uses the saved test vectors so nothing is encoded again
    probs = net.predict_proba(Xev) + letters.predict_proba(ev["message"].apply(clean))
    return (model.classes_[probs.argmax(axis=1)] == ev["sentiment"].to_numpy()).mean() * 100


def train_net(path):
    d = np.load(path)
    net.partial_fit(d["X"].astype(np.float32), d["y"], classes=CLASSES)


# start a new run, or continue from local_model.pkl
if os.path.exists("local_model.pkl"):
    model = joblib.load("local_model.pkl")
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

start, done_before = time.time(), model.trained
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

        path = f"vectors/{part:02d}_{i:06d}.npz"
        if not os.path.exists(path):  # encoded comments are kept, so stopping or retraining never encodes them twice
            np.savez("vectors/tmp.npz", X=Encoder().transform(comments).astype(np.float16), y=rows["sentiment"].to_numpy(str))
            os.replace("vectors/tmp.npz", path)
        train_net(path)

        model.trained += len(rows)
        hours_left = max(TOTAL_TRAIN - model.trained, 0) * (time.time() - start) / (model.trained - done_before) / 3600
        line = (f"part {part + 1} of {PARTS} | {len(rows) / (time.time() - t):.0f} comments/sec "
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
