import os
import shutil
import time
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv
from incremental import run_incremental

load_dotenv()
folder = Path(os.getenv("CSV_FOLDER"))
done = folder / "done"
failed = folder / "failed"
done.mkdir(exist_ok=True)
failed.mkdir(exist_ok=True)

# incremental needs a trained model, so the first CSV must go through the app
if not os.path.exists("sentiment_model.pkl"):
    print("No model yet. Upload the first CSV in the app.")
    raise SystemExit

for file in sorted(folder.glob("*.csv")):
    print(f"Processing {file.name}")
    try:
        print(run_incremental(pd.read_csv(file)))
        target = done
    except Exception as e:
        print(f"Failed: {e}")
        target = failed
    shutil.move(str(file), str(target / f"{int(time.time())}_{file.name}"))