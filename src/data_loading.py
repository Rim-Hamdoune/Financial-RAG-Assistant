"""Chargement des annotations FinanceBench, des PDF, et inventaire."""
import pandas as pd
import pymupdf
from pathlib import Path
from . import config


def doc_stem(name) -> str:
    """'3M_2018_10K.pdf' -> '3M_2018_10K' (ne retire que l'extension .pdf)."""
    s = Path(str(name)).name
    return s[:-4] if s.lower().endswith(".pdf") else s


def _find(folder: Path, pattern: str):
    hits = sorted(folder.rglob(pattern))
    return hits[0] if hits else None


def load_questions() -> pd.DataFrame:
    path = _find(config.ANNOTATIONS_DIR, "*open_source*.jsonl")
    if path is None:
        raise FileNotFoundError(f"Aucun *open_source*.jsonl dans {config.ANNOTATIONS_DIR}")
    return pd.read_json(path, lines=True)


def load_documents():
    path = _find(config.ANNOTATIONS_DIR, "*document_information*.jsonl")
    return pd.read_json(path, lines=True) if path else None


def list_pdfs():
    return sorted(config.PDF_DIR.rglob("*.pdf"))


def selected_doc_names(questions: pd.DataFrame) -> set:
    return set(questions["doc_name"].dropna().astype(str).map(doc_stem))


def select_pdfs(pdf_files, names):
    selected = [p for p in pdf_files if doc_stem(p.name) in names]
    missing = names - {doc_stem(p.name) for p in selected}
    return selected, missing


def get_evidence(row) -> list:
    """Liste de dicts {doc_id, page, text} pour une ligne de questions."""
    ev = row.get("evidence") if hasattr(row, "get") else None
    if not isinstance(ev, (list, tuple)):
        return []
    out = []
    for e in ev:
        if not isinstance(e, dict):
            continue
        page = e.get("evidence_page_num")
        out.append({
            "doc_id": doc_stem(e.get("doc_name", row.get("doc_name", ""))),
            "page": None if page is None or pd.isna(page) else int(page),
            "text": e.get("evidence_text", "") or "",
        })
    return out


def build_inventory(selected_pdfs, questions: pd.DataFrame, documents=None) -> pd.DataFrame:
    rows = []
    for pdf in selected_pdfs:
        with pymupdf.open(pdf) as d:
            n_pages = len(d)
        rows.append({
            "doc_id": pdf.stem,
            "filename": pdf.name,
            "format": "PDF",
            "number_of_pages": n_pages,
            "size_mb": round(pdf.stat().st_size / 1024 ** 2, 2),
        })
    inv = pd.DataFrame(rows)

    # metadonnees : financebench_document_information si dispo, sinon colonnes de questions
    meta_cols = ["company", "doc_type", "doc_period", "gics_sector"]
    meta = documents.copy() if (documents is not None and "doc_name" in documents) else questions.copy()
    if "doc_name" in meta:
        meta["doc_id"] = meta["doc_name"].astype(str).map(doc_stem)
        keep = ["doc_id"] + [c for c in meta_cols if c in meta.columns]
        meta = meta[keep].drop_duplicates("doc_id")
        inv = inv.merge(meta, on="doc_id", how="left")

    qcount = (questions["doc_name"].astype(str).map(doc_stem)
              .value_counts().rename("n_questions").rename_axis("doc_id").reset_index())
    return inv.merge(qcount, on="doc_id", how="left")
