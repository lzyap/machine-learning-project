import json
import os
import time
import zlib
from datetime import datetime
import pandas as pd
from sqlalchemy import text
from db import engine, company_engine

BATCH = 10000
MAX_ROWS = None  # only used when you run this file in the terminal. None = everything, 20000 = short test
TOTAL = 9_955_201  # labeled rows in the first copy, only used for the "hours left" estimate
SAFETY_DAYS = 7  # a refresh starts 7 days before our newest row, in case some rows arrived late
LABELED = "sentiment IN ('Positive','Neutral','Negative') AND message IS NOT NULL"

# every column of the company table, in the same order
COLS = ["cid", "pid", "upid", "uid", "username", "page_type", "message", "source", "permalink",
        "comment_count", "like_count", "sentiment", "sentiment_by", "created_time",
        "created_timestamp", "updated_at", "inserted_at"]

# same columns and types as the company table.
# Not copied, because MySQL doesn't have them: SHARD KEY, SORT KEY, FULLTEXT USING VERSION 2.
# pid and upid are shorter, because MySQL can't use varchar(2083) in a primary key.
# trained and is_test are our own columns.
CREATE = """
CREATE TABLE IF NOT EXISTS page_post_comments (
    cid varchar(32) CHARACTER SET utf8mb4 COLLATE utf8mb4_bin NOT NULL,
    pid varchar(32) CHARACTER SET utf8mb4 COLLATE utf8mb4_bin NOT NULL,
    upid varchar(48) CHARACTER SET utf8mb4 COLLATE utf8mb4_bin NOT NULL,
    uid varchar(2083) DEFAULT NULL,
    username varchar(2083) DEFAULT NULL,
    page_type varchar(255) NOT NULL,
    message text,
    source varchar(255) DEFAULT NULL,
    permalink varchar(2083) DEFAULT NULL,
    comment_count int DEFAULT 0,
    like_count int DEFAULT 0,
    sentiment varchar(255) DEFAULT NULL,
    sentiment_by varchar(255) DEFAULT NULL,
    created_time datetime DEFAULT NULL,
    created_timestamp datetime DEFAULT NULL,
    updated_at datetime NOT NULL DEFAULT CURRENT_TIMESTAMP,
    inserted_at datetime NOT NULL DEFAULT CURRENT_TIMESTAMP,
    trained tinyint NOT NULL DEFAULT 0,
    is_test tinyint NOT NULL DEFAULT 0,
    PRIMARY KEY (cid, pid, upid),
    KEY index_sentiment_status (sentiment, sentiment_by),
    KEY index_created_timestamp (created_timestamp),
    KEY index_upid (upid),
    KEY index_pid (pid)
) CHARACTER SET utf8mb4 COLLATE utf8mb4_general_ci
"""

# new rows are inserted, rows that already exist are updated.
# trained and is_test are never updated, so a re-sync keeps them.
UPSERT = text(
    f"INSERT INTO page_post_comments ({', '.join(COLS)}, is_test) "
    f"VALUES ({', '.join(':' + c for c in COLS)}, :is_test) "
    "ON DUPLICATE KEY UPDATE " + ", ".join(f"{c} = VALUES({c})" for c in COLS[3:])
)


def log(line):
    line = f"{datetime.now():%Y-%m-%d %H:%M} | {line}"
    print(line)
    with open("sync_log.txt", "a") as f:
        f.write(line + "\n")


def save(cp):
    with open("sync_checkpoint.tmp", "w") as f:
        json.dump(cp, f)
    os.replace("sync_checkpoint.tmp", "sync_checkpoint.json")  # a crash can't leave a half-written file


def read_batch(last_cid, since=None):
    """since = None: all labeled rows. since = a time: only rows inserted at or after that time."""
    filter_since = "AND inserted_at >= :s " if since else ""
    params = {"c": last_cid}
    if since:
        params["s"] = since
    for attempt in range(1, 31):  # their server sometimes drops the connection, so retry
        try:
            return pd.read_sql(
                text(f"SELECT {', '.join(COLS)} FROM page_post_comments WHERE {LABELED} "
                     f"{filter_since}AND cid >= :c ORDER BY cid LIMIT {BATCH}"),
                company_engine,
                params=params,
            )
        except Exception as e:
            log(f"READ FAILED (try {attempt} of 30): {str(e)[:150]}")
            company_engine.dispose()
            time.sleep(60)
    raise RuntimeError("could not read from the company database")


def upsert_batch(df):
    df = df.assign(is_test=df["cid"].apply(lambda c: int(zlib.crc32(c.encode()) % 5 == 0)))
    df = df.astype(object).where(df.notna(), None)  # NaN/NaT -> NULL
    with engine.begin() as conn:
        conn.execute(UPSERT, df.to_dict("records"))


def sync(max_rows=None, progress=None):
    """First time: copies the whole table (and continues where it stopped if interrupted).
    After the first copy is finished: copies only the new rows, found by inserted_at.
    Returns the number of rows in the local table."""
    with engine.begin() as conn:
        conn.execute(text(CREATE))

    cp = {"last_cid": "", "batch": 0, "copied": 0}
    if os.path.exists("sync_checkpoint.json"):
        with open("sync_checkpoint.json") as f:
            cp = json.load(f)
    refresh = cp.get("done", False)

    if refresh:
        # start 7 days before the newest row we already have
        newest = pd.read_sql(text("SELECT MAX(inserted_at) AS t FROM page_post_comments"), engine)["t"].iloc[0]
        if pd.isna(newest):
            raise RuntimeError("the local table is empty, delete sync_checkpoint.json and sync again")
        since = (newest - pd.Timedelta(days=SAFETY_DAYS)).strftime("%Y-%m-%d %H:%M:%S")
        count = int(pd.read_sql(
            text(f"SELECT COUNT(*) AS n FROM page_post_comments WHERE {LABELED} AND inserted_at >= :s"),
            company_engine, params={"s": since},
        )["n"].iloc[0])
        cp = {"last_cid": "", "batch": 0, "copied": 0}  # a refresh is short, so it always starts from the first cid
        limit = max_rows or count
        log(f"REFRESH: copying rows inserted since {since} ({count:,} rows)")
    else:
        since = None
        limit = max_rows or TOTAL
        log(f"RESUMING after batch {cp['batch']}" if cp["batch"] else "STARTING a new copy")

    start, copied_now, finished = time.time(), 0, False
    while True:
        t = time.time()
        df = read_batch(cp["last_cid"], since)
        if df.empty:
            finished = True
            break
        upsert_batch(df)

        cp["last_cid"] = df["cid"].iloc[-1]
        cp["batch"] += 1
        cp["copied"] += len(df)
        copied_now += len(df)
        if not refresh:
            save(cp)

        hours_left = max(limit - cp["copied"], 0) * (time.time() - start) / copied_now / 3600
        log(f"batch {cp['batch']} | {len(df)} rows | {len(df) / (time.time() - t):.0f} rows/sec "
            f"| {cp['copied']:,} of {limit:,} copied | about {hours_left:.1f} hours left")
        if progress:
            progress(cp["copied"], limit)

        if len(df) < BATCH:
            finished = True
            break
        if max_rows and cp["copied"] >= max_rows:
            break

    if finished and not refresh:
        cp["done"] = True  # from now on, a sync only copies new rows
        save(cp)

    with engine.connect() as conn:
        n = conn.execute(text("SELECT COUNT(*) FROM page_post_comments")).scalar()
    log(f"DONE | {n:,} rows in the local table")
    return n


if __name__ == "__main__":
    sync(MAX_ROWS)