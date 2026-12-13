"""Récupération des passages pour la chaîne RAG (personne B).

Fonction utilisée par la chaîne :
    retrieve(question, k=DEFAULT_K, corpus=None) -> list[dict]

Chaque passage renvoyé est un dictionnaire :
    rank        rang (1 = le plus proche)
    passage_id  identifiant unique, à citer par le LLM (ex. "FB_000123", "finqa::000000025")
    text        texte du passage
    doc_id      document d'origine (ex. "3M_2018_10K", ou l'extrait FinQA "000000025")
    corpus      "finqa" ou "financebench"
    page        page imprimée du rapport (FinanceBench) ou None (FinQA)
    section     section du rapport (FinanceBench) ou None
    position    repère dans le document (fenêtre FinQA, numéro de passage FinanceBench)
    source      fichier d'origine
    reference   référence lisible pour l'affichage (ex. "3M_2018_10K, p. 60 – ITEM 8 ...")
    score       similarité cosinus avec la question

Exemple :
    from retrieval import retrieve
    for p in retrieve("What is the FY2018 capital expenditure amount for 3M?", k=5):
        print(p["rank"], p["reference"], p["passage_id"])
"""
from functools import lru_cache

from common import DEFAULT_K, INDEX_DIR, _present, format_reference
from search import Retriever


@lru_cache(maxsize=1)
def _retriever(index_dir: str = str(INDEX_DIR)) -> Retriever:
    """L'index et le modèle ne sont chargés qu'une fois, au premier appel."""
    return Retriever(index_dir)


def _to_passage(row: dict, rank: int) -> dict:
    page = int(float(row["page_label"])) if _present(row.get("page_label")) else None
    return {
        "rank": rank,
        "passage_id": row["passage_id"],
        "text": row["text"],
        "doc_id": row["doc_id"],
        "corpus": row["corpus"],
        "page": page,
        "section": row["section"] if _present(row.get("section")) else None,
        "position": row.get("position"),
        "source": row.get("source"),
        "reference": format_reference(row),
        "score": round(float(row["score"]), 4),
    }


def retrieve(question: str, k: int = DEFAULT_K, corpus: str | None = None) -> list[dict]:
    """Renvoie les k passages les plus proches de la question (tous corpus, ou un seul)."""
    hits = _retriever().search(question, k=k, corpus=corpus)
    return [_to_passage(row, rank) for rank, row in enumerate(hits.to_dict("records"), 1)]


def get_passage(passage_id: str) -> dict | None:
    """Retrouve un passage complet à partir de son identifiant (pour consulter une source)."""
    passages = _retriever().passages
    match = passages[passages["passage_id"] == passage_id]
    if match.empty:
        return None
    return _to_passage({**match.iloc[0].to_dict(), "score": float("nan")}, rank=0)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Tester la récupération seule.")
    ap.add_argument("question")
    ap.add_argument("-k", type=int, default=DEFAULT_K)
    ap.add_argument("--corpus", choices=["finqa", "financebench"])
    a = ap.parse_args()
    for p in retrieve(a.question, a.k, a.corpus):
        print(f"#{p['rank']}  {p['score']:.3f}  [{p['passage_id']}]  {p['reference']}")
        print(f"     {p['text'][:200]}…\n")
