import hmac
import os
import re
import time
from pathlib import Path
import altair as alt
import joblib
import pandas as pd
import streamlit as st
from db import engine
from encoder import clean
from sync_company import sync


def read_log(path):
    return Path(path).read_text() if os.path.exists(path) else ""


def show_log(log):
    with st.expander("Log"):
        st.text("\n".join(log.splitlines()[:-301:-1]) or "Nothing logged yet.")


def button(label, disabled=False):
    # greyed out with a spinner from the click until the work sets busy back to None, so it can't be pressed twice
    busy = st.session_state.get("busy")
    st.button(label, key=label, icon="spinner" if busy == label else None, disabled=disabled or bool(busy),
              on_click=lambda: st.session_state.update(busy=label))
    return busy == label


def training_status():
    log = read_log("train_log.txt")
    if not log:
        return "Not started"
    if "DONE" in log.splitlines()[-1]:
        return "Done"
    # a line is logged every few minutes, so 30 quiet minutes means it stopped
    return "Running" if time.time() - os.path.getmtime("train_log.txt") < 1800 else "Stopped"


@st.cache_data(ttl=3600)  # counting 10 million rows is slow, so the result is kept for an hour
def label_counts():
    return pd.read_sql("SELECT sentiment, COUNT(*) AS n FROM page_post_comments GROUP BY sentiment", engine)


@st.fragment(run_every=60)
def training():
    log = read_log("train_log.txt")
    batches = re.findall(r"([\d,]+) of ([\d,]+) trained.*about ([\d.]+) hours left", log)
    done, total, hours = batches[-1] if batches else ("0", "1", "-")
    accuracies = re.findall(r"accuracy (?:now )?([\d.]+)%", log)

    c1, c2, c3 = st.columns(3)
    c1.metric("Status", training_status())
    c2.metric("Hours left", hours)
    c3.metric("Accuracy", accuracies[-1] + "%" if accuracies else "-")
    if batches:
        share = int(done.replace(",", "")) / int(total.replace(",", ""))
        st.progress(min(share, 1.0), text=f"{done} of {total} comments trained ({share * 100:.1f}%)")
    points = re.findall(r"([\d,]+) of [\d,]+ trained.*accuracy now ([\d.]+)%", log)
    if points:
        df = pd.DataFrame(points, columns=["Comments trained", "Accuracy %"]).replace(",", "", regex=True).astype(float)
        # st.line_chart starts at 0%, which would hide a change from 71% to 73%
        st.altair_chart(alt.Chart(df).mark_line(point=True).encode(
            x="Comments trained:Q", y=alt.Y("Accuracy %:Q", scale=alt.Scale(zero=False))))
    show_log(log)


st.title("Comment Sentiment Analysis")

if not st.session_state.get("logged_in"):
    entered = st.text_input("Password", type="password")
    if entered:
        if hmac.compare_digest(entered.encode(), os.environ["APP_PASSWORD"].encode()):
            st.session_state.logged_in = True
            st.rerun()
        time.sleep(2)  # slows down guessing
        st.error("Wrong password")
    st.stop()

tab1, tab2, tab3 = st.tabs(["Training", "Try a comment", "Data"])

with tab1:
    training()

with tab2:
    if not os.path.exists("local_model.pkl"):
        st.info("No model yet. Run train_local.py in the terminal.")
    else:
        comment = st.text_area("Enter a comment")
        if button("Analyze"):
            try:
                if comment.strip():
                    model = joblib.load("local_model.pkl")
                    st.session_state.scores = sorted(zip(model.predict_proba([clean(comment)])[0], model.classes_), reverse=True)
            finally:
                st.session_state.busy = None
            st.rerun()
        for p, label in st.session_state.get("scores", []):
            st.progress(float(p), text=f"{label}: {p * 100:.1f}%")

with tab3:
    for col, row in zip(st.columns(3), label_counts().itertuples()):
        col.metric(row.sentiment, f"{row.n:,}")

    # new rows would change the test set, so syncing waits until training is done
    locked = training_status() != "Done"
    if locked:
        st.caption("Sync unlocks when training is done.")
    if button("Sync new comments", disabled=locked) and not locked:
        try:
            bar = st.progress(0, text="Syncing")
            sync(progress=lambda done, total: bar.progress(min(done / total, 1.0), text=f"Syncing: {done:,} of {total:,} rows"))
            label_counts.clear()
        finally:
            st.session_state.busy = None
        st.rerun()
    show_log(read_log("sync_log.txt"))
