import os
import joblib
import pandas as pd
import streamlit as st
from sqlalchemy import text
from db import engine
from initial import run_initial, clean
from incremental import run_incremental

COMMENTS_TABLE = "comments"
st.title("Comment Sentiment")

# Streamlit's memory between reruns
if "key" not in st.session_state:
    st.session_state.key = 0
if "result" not in st.session_state:
    st.session_state.result = None

# reset button
if st.sidebar.button("Reset database and model"):
    with engine.begin() as conn:
        conn.execute(text(f"TRUNCATE TABLE {COMMENTS_TABLE}"))
    if os.path.exists("sentiment_model.pkl"):
        os.remove("sentiment_model.pkl")
    st.session_state.result = None
    st.rerun()

# first upload = no test rows yet
with engine.connect() as conn:
    first_time = conn.execute(text(f"SELECT COUNT(*) FROM {COMMENTS_TABLE} WHERE is_test = 1")).scalar() == 0

tab1, tab2 = st.tabs(["Upload CSV", "Single comment"])

with tab1:
    # new key = fresh empty uploader
    file = st.file_uploader("CSV file", type="csv", key=st.session_state.key)

    if file is not None and st.button("Process"):
        df = pd.read_csv(file)
        st.session_state.result = run_initial(df) if first_time else run_incremental(df)
        st.session_state.key += 1
        st.rerun()

    # stats stay until the next upload finishes
    r = st.session_state.result
    if r:
        st.write(f"Rows added: {r['rows']}")
        st.write(f"Trained on: {r['trained_on']}")
        st.write(f"Accuracy: {r['accuracy']:.2f}%")

with tab2:
    if os.path.exists("sentiment_model.pkl"):
        comment = st.text_area("Enter a comment")
        if st.button("Analyze") and comment.strip():
            pipe = joblib.load("sentiment_model.pkl")
            probs = pipe.predict_proba([clean(comment)])[0]
            st.write(f"**{pipe.classes_[probs.argmax()]}** ({probs.max() * 100:.2f}%)")