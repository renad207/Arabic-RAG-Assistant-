import re
import json
from pathlib import Path

import faiss
import pandas as pd
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-m3"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INDEX = PROJECT_ROOT / "index" / "faiss_index.bin"
DEFAULT_IDS = PROJECT_ROOT / "index" / "passage_ids.json"
DEFAULT_PASSAGES = PROJECT_ROOT / "data" / "passages.csv"


def clean_text(text):
    if not isinstance(text, str):
        return ""
    return re.sub(r"\\(?=[^\w])", "", text)



class ArabicRetriever:

    def __init__(self, index_path, ids_path, passages_path, model=None):
        self.model = model or SentenceTransformer(MODEL_NAME)
        self.model.max_seq_length = 512

        self.index = faiss.read_index(str(index_path))

        with open(ids_path, "r", encoding="utf-8") as f:
            self.passage_ids = json.load(f)

        self.passages = pd.read_csv(passages_path, encoding="utf-8-sig")
        self.passages = self.passages.set_index("passage_id")

    def retrieve(self, query, top_k=5):
        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        ).astype("float32")

        scores, indices = self.index.search(query_embedding, top_k)

        results = []

        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue

            passage_id = self.passage_ids[idx]
            passage = self.passages.loc[passage_id]

            title = passage["passage_title"]

            results.append({
                "passage_id": passage_id,
                "text": clean_text(passage["passage_clean"]),
                "score": float(score),
                "source": passage["source_url"],
                "title": title if isinstance(title, str) else ""
            })

        return results


_retriever = None


def retrieve(
    query,
    top_k=5,
    index_path=None,
    ids_path=None,
    passages_path=None
):
    global _retriever

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string")

    index_path = Path(index_path) if index_path else DEFAULT_INDEX
    ids_path = Path(ids_path) if ids_path else DEFAULT_IDS
    passages_path = Path(passages_path) if passages_path else DEFAULT_PASSAGES

    if _retriever is None:
        _retriever = ArabicRetriever(
            index_path=index_path,
            ids_path=ids_path,
            passages_path=passages_path
        )

    return _retriever.retrieve(query, top_k)
