"""Constantes et fonctions partagées par tous les scripts (personne B)."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FINQA_DIR = DATA / "finqa_retrieval"
PROCESSED = ROOT / "processed"
INDEX_DIR = ROOT / "index"
RESULTS = ROOT / "results"

# Passages des deux corpus (FinanceBench : produit par la personne A, voir src/config.py)
FINQA_PASSAGES = PROCESSED / "finqa_passages.parquet"
FB_PASSAGES = DATA / "processed" / "financebench_passages.parquet"
PASSAGE_FILES = [FINQA_PASSAGES, FB_PASSAGES]

# Nombre de passages transmis au LLM (choix justifié par 05_choose_k.py)
DEFAULT_K = 5

# Format commun des passages, à partager avec la personne A (FinanceBench).
# Toute autre colonne est autorisée en plus (ex. orig_id).
PASSAGE_COLUMNS = ["passage_id", "text", "doc_id", "position", "source", "corpus"]

# Corpus en anglais financier -> modèle anglais. bge-small est rapide sur CPU ;
# passer à "BAAI/bge-base-en-v1.5" si la machine le permet.
DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


def query_prefix(model_name: str) -> str:
    """Instruction à ajouter devant les questions selon le modèle."""
    m = model_name.lower()
    if "bge" in m and "-en" in m:
        return "Represent this sentence for searching relevant passages: "
    if "e5" in m:
        return "query: "
    return ""


def passage_prefix(model_name: str) -> str:
    return "passage: " if "e5" in model_name.lower() else ""


def pick(df: pd.DataFrame, candidates, what: str) -> str:
    """Trouve la colonne correspondante parmi plusieurs noms possibles."""
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(f"Colonne '{what}' introuvable. Colonnes disponibles : {list(df.columns)}")


CORPUS_ID = ["_id", "id", "corpus-id", "corpus_id", "doc_id", "pid"]
CORPUS_TEXT = ["text", "content", "passage", "context"]
QUERY_ID = ["_id", "id", "query-id", "query_id", "qid"]
QUERY_TEXT = ["text", "query", "question"]
QREL_QID = ["query-id", "query_id", "qid"]
QREL_CID = ["corpus-id", "corpus_id", "doc_id", "pid"]
QREL_SCORE = ["score", "relevance", "label"]


def validate_passages(df: pd.DataFrame) -> None:
    missing = [c for c in PASSAGE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes : {missing}")
    dup = df["passage_id"].duplicated().sum()
    if dup:
        raise ValueError(f"{dup} passage_id en double")
    empty = (df["text"].fillna("").str.strip() == "").sum()
    if empty:
        raise ValueError(f"{empty} passages vides")


def _present(v) -> bool:
    return v is not None and not (isinstance(v, float) and v != v) and str(v).strip() not in ("", "nan", "None")


def format_reference(p: dict) -> str:
    """Référence lisible d'un passage, pour l'affichage des sources.
    FinanceBench : document, page imprimée et section ; FinQA : extrait et fenêtre."""
    if p.get("corpus") == "financebench":
        ref = f"{p['doc_id']}, p. {int(float(p['page_label']))}" if _present(p.get("page_label")) else str(p["doc_id"])
        if _present(p.get("section")):
            ref += f" – {p['section']}"
        return ref
    ref = f"FinQA {p['doc_id']}"
    if _present(p.get("position")) and p["position"] != "passage entier":
        ref += f", {p['position']}"
    return ref
