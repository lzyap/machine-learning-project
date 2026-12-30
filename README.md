# Comment Sentiment Classifier

Reads TikTok comments and says **Positive**, **Neutral** or **Negative**.

```
company database (read only)
      |  sync_company.py: copies 9,955,201 labeled comments
      v
my local MySQL
      |  train_local.py: about 99% to learn from, 112,288 fixed comments to check with
      v
current_model.pkl  --->  app.py
```

## The model

Two models vote, and the answer is the average of both. The letter side learns from every training comment. The meaning side learns from about 930,000 of them, because encoding is the slow part.

- **Meaning:** `paraphrase-multilingual-mpnet-base-v2` turns a comment into 768 numbers, then a neural net (`MLPClassifier`) reads them.
- **Letters:** chunks of 1 to 4 letters or emojis (`HashingVectorizer`), then `SGDClassifier`. Good for slang and typos.

Training goes through 50 random parts of about 185,000 comments. Only the first 5 parts are encoded, about 1.3 hours each. The other 45 are letters only, under a minute each. After each part it logs the accuracy and saves the model. At the end, the neural net goes over the encoded comments 5 more times. The old model got 66.7% on the same test comments.

## How to use it

1. **Open the app:** `./venv/bin/streamlit run app.py`
2. **Get new comments** (optional, over an hour): press Sync new comments in the Data tab. It's locked until a training run is done. It deletes `vectors/`, because the rows changed, so the next training encodes everything again.
3. **Train** (about 8 hours): press Start new training in the Training tab. The current model and its log move to `old_runs/` first.
4. **Pause and continue** with the same button. It goes back to the start of the current part, but doesn't encode anything twice. To stop for good and unlock Sync: pause, then press Reset this run.
5. **Compare models** in the Try a comment tab. Models in `old_runs/` can be renamed, just give the `.txt` log the same name. Don't rename `current_model.pkl`.

Training and syncing keep going when the browser is closed, but keep a WSL terminal open. MySQL starts by itself with WSL. If it doesn't: `sudo service mysql start`

## Set up once

```
python3 -m venv venv
./venv/bin/pip install -r requirements.txt
./venv/bin/python -c "from sentence_transformers import SentenceTransformer as S; S('paraphrase-multilingual-mpnet-base-v2')"  # downloads the encoder
cp .env.example .env  # then fill it in
./venv/bin/python sync_company.py  # copies the data
```

## Files

| File | What it does |
| --- | --- |
| `app.py` | The app: Training, Try a comment, Data |
| `train_local.py` | Trains the model |
| `sync_company.py` | Copies the company data to my MySQL |
| `encoder.py` | Cleans a comment and turns it into numbers |
| `db.py` | The two database connections |
| `test_comments.pkl`, `test_vectors.npy` | The fixed test comments, and the same ones encoded |
| `vectors/` | Training comments that are already encoded |

## Next plan

After a sync, encode only the new comments instead of all of them.
