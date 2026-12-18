import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.base import BaseEstimator, TransformerMixin

ENCODER_NAME = "paraphrase-multilingual-mpnet-base-v2"
_model = None  # loaded once, the first time it's needed
progress = None  # the app sets this so the bar can update


class Encoder(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self  # nothing to learn, the model is already trained

    def transform(self, X):
        global _model
        if _model is None:
            _model = SentenceTransformer(ENCODER_NAME, device="cpu")
        X = list(X)
        out = []
        for i in range(0, len(X), 1000):
            out.append(_model.encode(X[i:i + 1000], batch_size=64, normalize_embeddings=True, show_progress_bar=False))
            if progress:
                progress(min(i + 1000, len(X)), len(X))
        return np.vstack(out) if out else np.empty((0, 384))