import shutil
import time
import zlib
from datetime import datetime
import pandas as pd
from sqlalchemy import text
from db import engine, company_engine

BATCH = 10000
LABELED = "sentiment IN ('Positive','Neutral','Negative') AND message IS NOT NULL"

# every column of the company table, in the same order
COLS = ["cid", "pid", "upid", "uid", "username", "page_type", "message", "source", "permalink",
        "comment_count", "like_count", "sentiment", "sentiment_by", "created_time",
        "created_timestamp", "updated_at", "inserted_at"]

# same columns and types as the company table.
# Not copied, because MySQL doesn't have them: SHARD KEY, SORT KEY, FULLTEXT USING VERSION 2.
# pid and upid are shorter, because MySQL can't use varchar(2083) in a primary key.
# is_test is our own column.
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
    is_test tinyint NOT NULL DEFAULT 0,
    PRIMARY KEY (cid, pid, upid),
    KEY index_sentiment_status (sentiment, sentiment_by),
    KEY index_created_timestamp (created_timestamp),
    KEY index_upid (upid),
    KEY index_pid (pid)
) CHARACTER SET utf8mb4 COLLATE utf8mb4_general_ci
"""

# new rows are inserted, rows that already exist are updated (is_test always stays the same)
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


def read_company(query, params=None):
    for attempt in range(1, 31):  # their server sometimes drops the connection, so retry
        try:
            return pd.read_sql(text(query), company_engine, params=params)
        except Exception as e:
            log(f"READ FAILED (try {attempt} of 30): {str(e)[:150]}")
            company_engine.dispose()
            time.sleep(60)
    raise RuntimeError("could not read from the company database")


def sync():
    """Copies every labeled comment, every time, so changed labels are picked up too. Takes over an hour."""
    log("STARTING")
    shutil.rmtree("vectors", ignore_errors=True)  # new rows shift the batches, so the encoded ones wouldn't match anymore
    with engine.begin() as conn:
        conn.execute(text(CREATE))
    total = int(read_company(f"SELECT COUNT(*) AS n FROM page_post_comments WHERE {LABELED}")["n"].iloc[0])

    last_cid, copied, start = "", 0, time.time()
    while True:
        # >= and not >, because a few comments share a cid. The ones read twice are just updated
        df = read_company(f"SELECT {', '.join(COLS)} FROM page_post_comments WHERE {LABELED} "
                          f"AND cid >= :c ORDER BY cid LIMIT {BATCH}", {"c": last_cid})
        if df.empty:
            break
        df["is_test"] = df["cid"].apply(lambda c: int(zlib.crc32(c.encode()) % 5 == 0))
        rows = df.astype(object).where(df.notna(), None)  # NaN/NaT -> NULL
        with engine.begin() as conn:
            conn.execute(UPSERT, rows.to_dict("records"))

        last_cid = df["cid"].iloc[-1]
        copied += len(df)
        hours_left = max(total - copied, 0) * (time.time() - start) / copied / 3600
        log(f"{copied:,} of {total:,} copied | about {hours_left:.1f} hours left")
        if len(df) < BATCH:
            break
    log("DONE")


if __name__ == "__main__":
    sync()
