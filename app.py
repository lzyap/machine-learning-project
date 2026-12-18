import os
import re
import time
import joblib
import pandas as pd
import streamlit as st
from db import engine
from initial import clean
from sync_company import sync


def read_lines(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return f.read().splitlines()


def training_running():
    # the log is written every few minutes while training runs
    lines = read_lines("train_log.txt")
    recent = bool(lines) and time.time() - os.path.getmtime("train_log.txt") < 900
    return recent and "DONE" not in lines[-1]


@st.cache_data(ttl=3600)  # counting 10 million rows is slow, so the result is kept for an hour
def label_counts():
    return pd.read_sql("SELECT sentiment, COUNT(*) AS comments FROM page_post_comments GROUP BY sentiment", engine)


st.title("Comment Sentiment Analysis")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Sync", "Training", "Try a comment", "Charts", "History"])

with tab1:
    st.write("Copies the company table page_post_comments into your MySQL, 10,000 rows per batch. "
             "The first time it copies everything. After that it copies only the new rows (found by inserted_at). "
             "If it stops, click again and it continues.")
    running = training_running()
    if running:
        st.warning("Training is running, so syncing is switched off. New rows would change the table under it.")
    max_rows = st.number_input("Max rows (0 = all)", min_value=0, value=0, step=10000)

    if st.button("Sync from company database", disabled=running):
        bar = st.progress(0, text="Syncing")
        n = sync(
            int(max_rows) or None,
            lambda done, total: bar.progress(min(done / total, 1.0), text=f"Syncing: {done:,} of {total:,} rows"),
        )
        bar.empty()
        st.success(f"Done: {n:,} rows in the local table")

with tab2:
    st.write("Training runs in the terminal (train_local.py). This tab only shows how far it is.")
    lines = read_lines("train_log.txt")
    batch_lines = [l for l in lines if re.search(r"[\d,]+ of [\d,]+ trained", l)]
    if not batch_lines:
        st.info("No training yet.")
    else:
        last = batch_lines[-1]
        done, total = (int(x.replace(",", "")) for x in re.search(r"([\d,]+) of ([\d,]+) trained", last).groups())
        st.progress(done / total, text=f"{done:,} of {total:,} comments trained ({done / total * 100:.1f}%)")

        hours = re.search(r"about ([\d.]+) hours left", last)
        acc_lines = [l for l in lines if "accuracy" in l]
        acc = re.search(r"accuracy (?:now )?([\d.]+)%", acc_lines[-1]).group(1) + "%" if acc_lines else "-"
        c1, c2, c3 = st.columns(3)
        c1.metric("Status", "Running" if training_running() else "Not running")
        c2.metric("Hours left", hours.group(1) if hours else "-")
        c3.metric("Accuracy", acc)
        st.text("\n".join(lines[-5:]))
    st.button("Refresh")

with tab3:
    if not os.path.exists("local_model.pkl"):
        st.info("No model yet. Run train_local.py in the terminal.")
    else:
        comment = st.text_area("Enter a comment")
        if st.button("Analyze") and comment.strip():
            pipe = joblib.load("local_model.pkl")
            probs = pipe.predict_proba([clean(comment)])[0]
            st.write(f"**{pipe.classes_[probs.argmax()]}** ({probs.max() * 100:.2f}%)")

with tab4:
    st.caption("Comments per class (updated once an hour)")
    st.bar_chart(label_counts(), x="sentiment", y="comments")

    st.caption("Accuracy while training (checked every 10 batches)")
    points = []
    for line in read_lines("train_log.txt"):
        m = re.search(r"([\d,]+) of [\d,]+ trained.*accuracy now ([\d.]+)%", line)
        if m:
            points.append({"trained": int(m.group(1).replace(",", "")), "accuracy": float(m.group(2))})
    if len(points) < 2:
        st.info("Needs at least 2 accuracy checks to draw a line.")
    else:
        st.line_chart(pd.DataFrame(points), x="trained", y="accuracy")

with tab5:
    which = st.radio("Log", ["Training", "Sync"], horizontal=True)
    lines = read_lines("train_log.txt" if which == "Training" else "sync_log.txt")
    if lines:
        st.text("\n".join(reversed(lines[-300:])))  # newest first, last 300 lines
    else:
        st.info("Nothing logged yet.")
