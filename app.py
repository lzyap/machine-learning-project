import os
import re
import subprocess
import sys
import time
from pathlib import Path
import altair as alt
import joblib
import pandas as pd
import streamlit as st
from db import engine
from encoder import clean


def read_log(path):
    return Path(path).read_text() if os.path.exists(path) else ""


def show_log(log):
    with st.expander("Log"):
        st.text("\n".join(log.splitlines()[:-301:-1]) or "Nothing logged yet.")


def last_accuracy(log):
    found = re.findall(r"accuracy (?:now )?([\d.]+)%", log)
    return found[-1] + "%" if found else "-"


def model_name(path):
    log = read_log("train_log.txt" if path == "current_model.pkl" else path.replace(".pkl", ".txt"))  # an old model's log has the same name
    trained = re.findall(r"([\d,]+) of [\d,]+ trained.*accuracy now", log)  # the model is only saved on these lines
    saved = time.strftime("%d %b %Y %H:%M", time.localtime(os.path.getmtime(path)))
    return (f"{'Current model' if path == 'current_model.pkl' else Path(path).stem}, {saved}, "
            f"trained on {trained[-1] if trained else '-'}, accuracy {last_accuracy(log)}")


def button(label, work, disabled=False):
    # greyed out with a spinner from the click until the work is done, so it can't be pressed twice
    busy = st.session_state.get("busy")
    st.button(label, key=label, icon="spinner" if busy == label else None, disabled=disabled or bool(busy),
              on_click=lambda: st.session_state.update(busy=label))
    if busy == label:
        try:
            work()
        finally:
            st.session_state.busy = None
        st.rerun()


def running(script, command="pgrep"):  # command="pkill" stops it
    return subprocess.run([command, "-f", rf"python[0-9.]* {script}\.py$"], capture_output=True).returncode == 0


def start(script):
    with open(f"{script}_output.txt", "w") as out:  # its own session, so closing the app doesn't stop it
        subprocess.Popen([sys.executable, f"{script}.py"], stdout=out, stderr=out, start_new_session=True)
    time.sleep(1)


def show_crash(script):
    errors = re.findall(r"^\S*Error: .*", read_log(f"{script}_output.txt"), re.M)
    if errors and not running(script):
        st.error("It crashed. " + errors[-1])


def training_status():
    if running("train_local"):
        return "Running"
    log = read_log("train_log.txt")
    if not log:
        return "Not started"
    return "Done" if "DONE" in log.splitlines()[-1] else "Stopped"


def reset_run():  # keeps the old model and log, but training won't continue from them
    now = time.strftime("%Y-%m-%d_%H%M")
    os.makedirs("old_runs", exist_ok=True)
    for file in ("current_model.pkl", "train_log.txt"):
        if os.path.exists(file):
            os.replace(file, f"old_runs/model_{now}{Path(file).suffix}")


@st.cache_data(ttl=3600)  # counting 10 million rows is slow, so the result is kept for an hour
def label_counts(syncs):  # a finished sync changes the argument, so the rows are counted again
    return pd.read_sql("SELECT sentiment, COUNT(*) AS n FROM page_post_comments GROUP BY sentiment", engine)


@st.fragment(run_every=60)
def training():
    log = read_log("train_log.txt")
    batches = re.findall(r"([\d,]+) of ([\d,]+) trained.*about ([\d.]+) hours left", log)
    done, total, hours = batches[-1] if batches else ("0", "1", "-")

    c1, c2, c3 = st.columns(3)
    c1.metric("Status", training_status())
    c2.metric("Hours left", hours)
    c3.metric("Accuracy", last_accuracy(log))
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


@st.fragment(run_every=60)
def sync_progress():
    log = read_log("sync_log.txt")
    if running("sync_company") and log:
        st.caption(log.splitlines()[-1])
    show_log(log)


st.title("Comment Sentiment Analysis")
tab1, tab2, tab3 = st.tabs(["Training", "Try a comment", "Data"])

with tab1:
    training()
    status = training_status()
    syncing = running("sync_company")
    label = {"Running": "Pause training", "Stopped": "Continue training"}.get(status, "Start new training")
    busy = st.session_state.get("busy") or ""
    if busy.endswith("training"):  # a click keeps its own label, even if the training stopped since the page was drawn
        label = busy

    def press():
        if label == "Pause training":
            running("train_local", command="pkill")
            time.sleep(1)
        elif status != "Running" and not syncing:
            if status != "Stopped":
                reset_run()
            start("train_local")

    button(label, press, disabled=syncing)
    # moves a paused run to old_runs/, so a new one can start and Sync is unlocked
    button("Reset this run", lambda: status == "Stopped" and reset_run(), disabled=status != "Stopped")
    show_crash("train_local")

with tab2:
    models = [str(p) for p in [Path("current_model.pkl"), *sorted(Path("old_runs").glob("*.pkl"), reverse=True)] if p.exists()]
    if not models:
        st.info("No model yet. Press Start new training in the Training tab.")
    else:
        picked = st.multiselect("Models to compare (up to 3)", models, default=models[:1], format_func=model_name, max_selections=3)
        comment = st.text_area("Enter a comment")

        def analyze():
            st.session_state.results = []
            for path in picked if comment.strip() else []:
                model = joblib.load(path)
                scores = sorted(zip(model.predict_proba([clean(comment)])[0], model.classes_), reverse=True)
                st.session_state.results.append((model_name(path), scores))

        button("Analyze", analyze, disabled=not picked)
        results = st.session_state.get("results", [])
        for col, (name, scores) in zip(st.columns(len(results) or 1), results):
            col.markdown(f"**{name}**")
            for p, label in scores:
                col.progress(float(p), text=f"{label}: {p * 100:.1f}%")

with tab3:
    for col, row in zip(st.columns(3), label_counts(read_log("sync_log.txt").count("DONE")).itertuples()):
        col.metric(row.sentiment, f"{row.n:,}")
    # new rows in the middle of a run would change the data under it
    locked = training_status() in ("Running", "Stopped")
    syncing = running("sync_company")
    if locked:
        st.caption("Sync is locked until this training run is done. To sync now, pause it and press Reset this run.")
    button("Sync new comments", lambda: locked or syncing or start("sync_company"), disabled=locked or syncing)
    show_crash("sync_company")
    sync_progress()
