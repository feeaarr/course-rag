from __future__ import annotations

from typing import List, Optional

import numpy as np
from sentence_transformers import SentenceTransformer

from app import config

_model: Optional[SentenceTransformer] = None

def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model=SentenceTransformer(config.EMBED_MODEL_NAME)
    return _model

def _encode(texts:List[str]) -> np.ndarray:
    if not texts:
        dim =_get_model().get_sentence_embedding_dimension()
        return np.empty((0, dim), dtype=np.float32)

    model = _get_model()
    vecs =model.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    vecs = np.asarray(vecs, dtype=np.float32)

    n = len(texts)
    if vecs.ndim != 2 or vecs.shape[0] != n:
        raise RuntimeError(
            f"unexpected embedding shape: {vecs.shape}, expected ({n}, D)"
        )
    return vecs


# --------外部接口------------

def embed_documents(texts:List[str]) -> np.ndarray:
    return _encode(texts)

def embed_query(text:str) ->np.ndarray:
    return _encode([text])[0]