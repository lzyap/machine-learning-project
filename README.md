# Comment Sentiment Classifier

Reads TikTok comments. Says **Positive**, **Neutral** or **Negative**.

## What it is

- Data: the company table `page_post_comments`.
- 9,955,201 labeled comments. I copy them to my own local MySQL.
- Model: an encoder + a classifier.
- A Streamlit app shows the progress and tries a comment.

## Diagram

```
 COMPANY DATABASE: db_adqlo_sql.page_post_comments (read only)
          |
          |  sync_company.py
          v
 MY LOCAL MYSQL: sentiment_db.page_post_comments
 +----------------------+----------------------+
 | 80%  is_test = 0     | 20%  is_test = 1     |
 | for learning         | for checking         |
 +-----------+----------+-----------+----------+
             |                      |
             |  train_local.py      |  20,000 sample rows
             v                      v  used for testing
 encoder: comment -> 768 numbers    |  instead of full 20%
             |                      |
             v                      v
     classifier learns        classifier is checked
     (partial_fit)            (accuracy in the log)
             |
             v
stores in local_model.pkl  --->  app.py  "Try a comment"
```

One training batch:

```
read 10,000 rows -> clean -> encode -> learn -> save -> log
```

## How it works

1. **Sync:** `sync_company.py` copies the company table into my MySQL. It reads 10,000 rows at a time. It never writes to the company database.
2. **Split:** A formula on `cid` marks 20% of rows as `is_test = 1`. The same rows are always test rows.
3. **Train:** `train_local.py` reads the `is_test = 0` rows in `cid` order. Each batch: clean, encode, learn. Then it saves the model and a checkpoint.
4. **Check:** It keeps 20,000 test rows. Every 10 batches it logs the accuracy.
5. **Use:** The app loads `local_model.pkl` and labels a comment you type.

### The model

| Part | Setting |
| --- | --- |
| Encoder | `paraphrase-multilingual-mpnet-base-v2` (768 numbers per comment) |
| Classifier | `SGDClassifier`, `log_loss`, `alpha=0.0001`, `average=True` |
| Class weights | Negative 1.53, Neutral 0.86, Positive 0.84 |
| Learning | `partial_fit`, one pass, 10,000 rows per batch |

Settings that yielded the most accuracy

## Files

| File | What it does |
| --- | --- |
| `app.py` | Streamlit app: Sync, Training, Try a comment, Charts, History |
| `sync_company.py` | Copies company data to my local MySQL. Run again to copy only new rows |
| `train_local.py` | Trains the model in batches. Can resume |
| `encoder.py` | Turns a comment into numbers using an encoder |
| `db.py` | The two database connections (mine and the company's) |

Files made while running: `sync_checkpoint.json`, `sync_log.txt`, `train_checkpoint.json`, `train_log.txt`, `local_model.pkl`, `eval_vectors.npy`

## How to run

### Set up once

1. Make a virtual environment (`venv`).
2. Install:
   ```
   ./venv/bin/pip install pandas sqlalchemy pymysql python-dotenv scikit-learn sentence-transformers joblib numpy streamlit
   ```
3. Make a `.env` file:
   ```
   DB_USER=...
   DB_PASS=...
   DB_HOST=...
   DB_NAME=...
   ADQLO_USER=...
   ADQLO_PASS=...
   ADQLO_HOST=...
   ADQLO_PORT=...
   ADQLO_NAME=...
   ```
4. Add to `.gitignore`: 
   ```
   venv/
   __pycache__/
   *.pyc
   *.env
   *.csv
   *.log
   *.json
   *.npy
   *.pkl
   *_log.txt
   ```
### Every time

1. Start MySQL (after each WSL start):
   ```
   sudo service mysql start
   ```
2. **Copy the data:** Use the app's Sync tab to copy data.
3. **Train:** Run: train_local.py
4. **Watch:** Use the app's Training tab to watch the progress.
5. **App:** Run: streamlit run app.py

### Stop and continue

Press Ctrl+C to stop, run train_local.py again to continue. It continues from the last batch.

### Add new company data later

After training is done, click Sync in the app. It copies only new rows (by `inserted_at`).

## Next plans

1. **Train only new rows.** After a Sync, train on rows with `trained = 0`. Then set them to 1.
2. **Clean up.** Move `clean()` into `encoder.py`. Delete the old CSV files.
3. **Better accuracy.** Negative is weak: only 47% are correctly stated as negative.
4. **Changed labels.** Sync might miss a label that changes on an old row unless if `updated_at` changes then.
5. **Run on a schedule.** Find a way to combine cron and this current system.
