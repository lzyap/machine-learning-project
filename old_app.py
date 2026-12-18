import os
import shutil
import encoder
import re
from datetime import datetime
import joblib
import pandas as pd
import streamlit as st
from sqlalchemy import text
from db import engine
from initial import run_initial, clean
from incremental import run_incremental
from sync_company import sync


def log(line):
    line = f"{datetime.now():%Y-%m-%d %H:%M} | {line}"
    with open("upload_log.txt", "a") as f:
        f.write(line + "\n")
    st.success(line)

def show_progress(label):
    bar = st.progress(0, text=label)
    encoder.progress = lambda done, total: bar.progress(done / total, text=f"{label}: {done}/{total} comments")
    return bar

st.title("Comment Sentiment Analysis")

# reset only the incremental part: delete those rows and go back to the saved initial model
if st.sidebar.button("Reset incremental uploads"):
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM comments WHERE source = 'incremental'"))
    if os.path.exists("initial_model.pkl"):
        shutil.copy("initial_model.pkl", "sentiment_model.pkl")
    log("RESET incremental uploads")

has_model = os.path.exists("sentiment_model.pkl")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["Initial", "Incremental", "Test comment", "History", "Charts", "Sync"])

with tab1:
    if has_model:
        st.warning("Uploading a new initial dataset replaces everything, including all incremental uploads.")
    file = st.file_uploader("Initial CSV file", type="csv", key="initial")

    if file is not None and st.button("Process initial"):
        df = pd.read_csv(file)
        bar = show_progress("Initial upload")
        r = run_initial(df)
        bar.empty()
        encoder.progress = None
        if os.path.exists("upload_log.txt"):
            os.remove("upload_log.txt")  # new initial upload = fresh log
        log(f"INITIAL | file rows {len(df)} | added {r['rows']} | trained on {r['trained_on']} "
            f"| test set {r['test_rows']} | accuracy {r['accuracy']:.2f}%")

with tab2:
    if not has_model:
        st.info("Upload an initial dataset first.")
    else:
        file = st.file_uploader("Incremental CSV file", type="csv", key="incremental")

        if file is not None and st.button("Process incremental"):
            df = pd.read_csv(file)
            bar = show_progress("Incremental upload")
            r = run_incremental(df)
            bar.empty()
            encoder.progress = None
            log(f"INCREMENTAL | file rows {len(df)} | added {r['rows']} | trained on {r['trained_on']} "
                f"| accuracy {r['accuracy']:.2f}%")

with tab3:
    if has_model:
        comment = st.text_area("Enter a comment")
        if st.button("Analyze") and comment.strip():
            pipe = joblib.load("sentiment_model.pkl")
            probs = pipe.predict_proba([clean(comment)])[0]
            st.write(f"**{pipe.classes_[probs.argmax()]}** ({probs.max() * 100:.2f}%)")

with tab4:
    if os.path.exists("upload_log.txt"):
        with open("upload_log.txt") as f:
            st.text("\n".join(reversed(f.read().splitlines())))  # newest first
    else:
        st.info("Nothing logged yet.")

with tab5:
    st.subheader("Charts")

    st.caption("Labeled comments per class")
    counts = pd.read_sql(
        "SELECT sentiment, COUNT(*) AS comments FROM comments "
        "WHERE sentiment IS NOT NULL GROUP BY sentiment",
        engine,
    )
    if counts.empty:
        st.info("No labeled comments yet.")
    else:
        st.bar_chart(counts, x="sentiment", y="comments")

    st.caption("Accuracy after each upload")
    accs = []
    if os.path.exists("upload_log.txt"):
        with open("upload_log.txt") as f:
            for line in f:
                m = re.search(r"accuracy ([\d.]+)%", line)
                if m:
                    accs.append(float(m.group(1)))
    if len(accs) < 2:
        st.info("Needs at least 2 uploads to draw a line.")
    else:
        st.line_chart(pd.DataFrame({"upload": range(1, len(accs) + 1), "accuracy": accs}), x="upload", y="accuracy")

with tab6:
    st.write("Copies the company table page_post_comments into your MySQL, 10,000 rows per batch. "
             "If it stops, click again and it continues.")
    max_rows = st.number_input("Max rows (0 = all)", min_value=0, value=0, step=10000)

    if st.button("Sync from company database"):
        bar = st.progress(0, text="Syncing")
        n = sync(
            int(max_rows) or None,
            lambda done, total: bar.progress(min(done / total, 1.0), text=f"Syncing: {done:,} of {total:,} rows"),
        )
        bar.empty()
        log(f"SYNC | {n:,} rows in the local table")