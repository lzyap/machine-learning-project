import re
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.base import BaseEstimator, TransformerMixin

ENCODER_NAME = "paraphrase-multilingual-mpnet-base-v2"
_model = None  # loaded once, the first time it's needed


def clean(text):
    return re.sub(r"([a-zA-Z])\1{2,}", r"\1\1", str(text))  # slayyyy -> slayy


# current_model.pkl needs these two classes, so don't rename or move them
class Encoder(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self  # nothing to learn, the model is already trained

    def transform(self, X):
        global _model
        if _model is None:
            # cpu: the installed torch doesn't support this GPU. local files: asking Hugging Face for updates gives 429 errors
            _model = SentenceTransformer(ENCODER_NAME, device="cpu", local_files_only=True)
        return _model.encode(list(X), batch_size=64, normalize_embeddings=True, show_progress_bar=False)


# the final model: averages the encoder side and the letter side
class TwoModels:
    def __init__(self, encoder_side, letter_side):
        self.sides = [encoder_side, letter_side]
        self.classes_ = np.array(["Negative", "Neutral", "Positive"])  # alphabetical, same order as scikit-learn

    def predict_proba(self, X):
        return sum(side.predict_proba(X) for side in self.sides) / 2

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
