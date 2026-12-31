# Comment sentiment classifier

Labels TikTok comments Positive / Neutral / Negative. README.md has the diagram and run steps.

## Current flow
- `sync_company.py`: copies the whole company table -> local MySQL every time (over an hour). The app starts it in the background, like the training. The app locks it in the middle of a training run. Only ever read from the company database.
- `train_local.py`: averages two models: encoder + neural net, and hashed letters + SGD, letters on all rows, the neural net only on the first 5 of 50 parts (`NET_PARTS`, about 930,000 rows) because encoding is slow. Trains on everything except the test rows in `test_comments.pkl`, in 50 random parts, saves to and resumes from `current_model.pkl`, so that file is moved to `old_runs/` before a new run (the app's Start new training button does it). About 8 hours (estimate).
- `current_model.pkl` needs the class names in `encoder.py`, so don't rename them.
- `app.py`: Streamlit app. `encoder.py`: frozen `paraphrase-multilingual-mpnet-base-v2` (768 numbers, CPU). `db.py`: both connections.
- `clean()` lives in `encoder.py`. Training and the app must use the same one. `~/Code/lark_api` imports it too (and reads `current_model.pkl`, `train_log.txt`, `sync_log.txt` and `.env`).

## Old flow, in archive/ (git-ignored)
`main.py`, `confidence_prediction.py`, `initial.py` (the old full version), `incremental.py`, `watch_folder.py`, `old_app.py`, the notebooks, the CSVs, `sentiment_model.pkl`, `initial_model.pkl`, `vectors.npy`.

## Good to know
- Encoding is the slow part: about 40 comments/sec. Encoded training rows are kept in `vectors/`; delete that folder if the encoder or `clean()` changes. A sync deletes it, because new rows shift the batches.
- Accuracy is checked on about 112,000 fixed test rows after every part (`test_comments.pkl` and `test_vectors.npy`, frozen so scores stay comparable between runs, also after a sync). If the encoder or `clean()` changes, encode the same comments again.

## Rules
- Never open or print `.env`.
- Wrong ChatGPT labels are an accepted limit. Don't suggest relabeling.
- Keep changes small and simple. Pitch model changes before making them.
