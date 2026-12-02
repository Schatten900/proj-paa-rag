import re
import numpy as np
from gensim.models import Word2Vec, KeyedVectors
from ...config.settings import settings

_TOKEN = re.compile(r"\w+", re.UNICODE)

def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())

class Word2VecService:
    def __init__(self):
        self.kv = None

    def train(self, corpus):                     # corpus: iterável REINICIÁVEL de list[str]
        model = Word2Vec(
            sentences=corpus, vector_size=settings.W2V_DIM,
            window=5, min_count=settings.W2V_MIN_COUNT, sg=1, epochs=5, workers=settings.W2V_WORKERS,
        )
        model.wv.save(settings.W2V_MODEL_PATH)
        self.kv = model.wv

    def load(self):
        self.kv = KeyedVectors.load(settings.W2V_MODEL_PATH, mmap="r")

    def _mean(self, text: str):
        if self.kv is None:
            self.load()
        vecs = [self.kv[t] for t in tokenize(text) if t in self.kv.key_to_index]
        if not vecs:
            return None                          # cosseno de vetor nulo é indefinido
        return np.mean(vecs, axis=0).astype("float32").tolist()

    def embed_documents(self, chunks): return [self._mean(c) for c in chunks]
    def embed_query(self, text):       return self._mean(text)