# Comment Sentiment Classifier

Reads TikTok comments. Says **Positive**, **Neutral** or **Negative**.

## What it is

- Data: the company table `page_post_comments`.
- 9,955,201 labeled comments. I copy them to my own local MySQL.
- Model: an encoder + a neural net, averaged with a letter model.
- A Streamlit app shows the progress and tries a comment.

## Diagram

```
 COMPANY DATABASE: db_adqlo_sql.page_post_comments (read only)
          |
          |  sync_company.py
          v
 MY LOCAL MYSQL: sentiment_db.page_post_comments
 +----------------------+----------------------+
 | 99%  for learning    | 1%  for checking     |
 +-----------+----------+-----------+----------+
             |                      |
             |  train_local.py      |  about 112,000 rows
             v                      v
 encoder: comment -> 768 numbers    |
             |                      |
             v                      v
     both models learn        both models are checked
     (partial_fit)            (accuracy in the log)
             |
             v
stores in current_model.pkl  --->  app.py  "Try a comment"
```

One training part:

```
read about 185,000 rows -> clean -> (10,000 at a time: train letters -> encode -> train neural net -> log) -> save
```

## How it works

1. **Sync:** `sync_company.py` copies the whole company table into my MySQL, 10,000 rows at a time. Rows I already have are updated, so changed labels are picked up too. It never writes to the company database.
2. **Split:** A formula on `cid` marks 20% of rows as `is_test = 1`. About 120,000 of those are kept for testing, always the same ones. The rest are trained on too.
3. **Train:** `train_local.py` reads all the other rows in 50 random parts. Every comment trains both sides. Encoded comments are kept in `vectors/`, so they are never encoded twice.
4. **Check:** It logs the accuracy on the test rows after every part (about every 1.3 hours) and at the end.
5. **Use:** The app loads `current_model.pkl` and labels a comment you type.

### The model

Two models vote, and the final answer is the average of both.

| Part | Setting |
| --- | --- |
| Encoder side | `paraphrase-multilingual-mpnet-base-v2` (768 numbers per comment) + a neural net, `MLPClassifier((256,))`, trained on all comments |
| Letter side | `HashingVectorizer` (chunks of 1 to 4 letters or emojis) + `SGDClassifier`, `log_loss`, `alpha=0.000001`, trained on all comments |

Tested on 200,000 comments: 73.4% on the test rows (the old setup got 66.95%).

## Files

| File | What it does |
| --- | --- |
| `app.py` | Streamlit app: Training, Try a comment, Data |
| `sync_company.py` | Copies all company data to my local MySQL (over an hour) |
| `train_local.py` | Trains the model in batches. Can resume |
| `encoder.py` | Turns a comment into numbers using an encoder |
| `db.py` | The two database connections (mine and the company's) |

Files made while running: `sync_log.txt`, `vectors/`, `train_log.txt`, `current_model.pkl`, `test_comments.pkl` and `test_vectors.npy` (the test comments, the same ones in every run)

## How to run

### Set up once

1. Make a virtual environment (`venv`).
2. Install:
   ```
   ./venv/bin/pip install -r requirements.txt
   ./venv/bin/python -c "from sentence_transformers import SentenceTransformer as S; S('paraphrase-multilingual-mpnet-base-v2')"  # downloads the encoder once
   ```
3. Copy `.env.example` to `.env` and fill it in.
4. Copy the data: `./venv/bin/python sync_company.py`

### Every time

1. MySQL starts by itself with WSL. If it ever isn't running:
   ```
   sudo service mysql start
   ```
2. **Get new data** (optional, over an hour): press Sync in the app's Data tab. It's locked in the middle of a training run. Afterwards delete `vectors/` if it exists, because the rows changed. Everything gets encoded again, which takes about 3 days.
3. **Train:** Press Start new training in the app's Training tab. It moves the current model and its log to `old_runs/`, with the date and time in their names, and starts `train_local.py` in the background. You can close the browser tab, but keep a WSL terminal open. Models in `old_runs/` can be renamed to anything, just give the `.txt` log the same name. Don't rename `current_model.pkl`.
4. **Watch:** Use the app's Training tab to watch the progress.
5. **App:** Run: streamlit run app.py

### Stop and continue

To stop: `pkill -f train_local.py`. To continue: press Continue training in the app. It goes back to the start of the current part, but doesn't encode anything twice.

## Next plans

1. **Better accuracy.** Compare with the old model: 66.7% on the 112,288 test rows.
2. **Faster retraining.** After a sync, encode only the new comments instead of all of them.
