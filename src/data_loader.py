from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def load_passages(path=None):
    path = Path(path) if path else DATA_DIR / "passages.csv"
    return pd.read_csv(path, encoding="utf-8-sig")


def load_queries(path=None):
    path = Path(path) if path else DATA_DIR / "queries.csv"
    return pd.read_csv(path, encoding="utf-8-sig")


def load_qrels(path=None):
    path = Path(path) if path else DATA_DIR / "qrels.csv"
    return pd.read_csv(path, encoding="utf-8-sig")


def get_passage_corpus(path=None):
    passages = load_passages(path)
    return passages["passage_id"].tolist(), passages["passage_clean"].tolist()
