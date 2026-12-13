"""Étape 4 : interroger l'index et afficher les 3 premiers résultats avec leurs sources.

Lancement :
    python search.py                                   # 5 questions d'exemple
    python search.py -q "What was the change in revenue in 2009?"
    python search.py -q "..." --corpus finqa -k 5
Utilisable aussi depuis un notebook : from search import Retriever
"""
import argparse
import json
import textwrap
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from common import INDEX_DIR, format_reference


class Retriever:
    def __init__(self, index_dir=INDEX_DIR):
        d = Path(index_dir)
        self.config = json.loads((d / "config.json").read_text())
        self.index = faiss.read_index(str(d / "index.faiss"))
        self.passages = pd.read_parquet(d / "passages.parquet")
        self.model = SentenceTransformer(self.config["model"])

    def encode(self, questions):
        # Même modèle et même normalisation que les passages -> même espace vectoriel
        return self.model.encode([self.config["query_prefix"] + q for q in questions],
                                 normalize_embeddings=True, convert_to_numpy=True).astype("float32")

    def search_many(self, questions, k=3, corpus=None):
        q = self.encode(questions)
        if corpus is None:
            scores, ids = self.index.search(q, k)
        else:
            # Filtre FAISS : on ne cherche que parmi les passages du corpus demandé,
            # ce qui garantit k résultats même si l'autre corpus est beaucoup plus gros.
            allowed = np.flatnonzero((self.passages["corpus"] == corpus).to_numpy()).astype("int64")
            params = faiss.SearchParameters(sel=faiss.IDSelectorBatch(allowed))
            scores, ids = self.index.search(q, min(k, len(allowed)), params=params)
        results = []
        for s_row, i_row in zip(scores, ids):
            keep = i_row >= 0
            hits = self.passages.iloc[i_row[keep]].assign(score=s_row[keep])
            results.append(hits.reset_index(drop=True))
        return results

    def search(self, question, k=3, corpus=None):
        return self.search_many([question], k, corpus)[0]


def show(question, hits):
    print(f"\n{'=' * 90}\nQ : {question}")
    for rank, h in enumerate(hits.itertuples(), 1):
        print(f"\n  #{rank}  score={h.score:.3f}  [{h.corpus}] {h.passage_id}")
        print(f"      source : {h.source} | {format_reference(h._asdict())}")
        print(textwrap.indent(textwrap.fill(h.text[:400] + ("…" if len(h.text) > 400 else ""), 86), "      "))


EXAMPLES = [  # à remplacer par les 5 questions du cas d'usage
    "What was the percentage change in net revenue between 2008 and 2009?",
    "How much did the company spend on share repurchases?",
    "What is the total amount of long-term debt due in the next five years?",
    "What was the operating margin in the most recent fiscal year?",
    "How did the effective tax rate change compared to the prior year?",
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-q", "--query", action="append")
    ap.add_argument("-k", type=int, default=3)
    ap.add_argument("--corpus", choices=["finqa", "financebench"])
    ap.add_argument("--index", default=str(INDEX_DIR))
    a = ap.parse_args()
    r = Retriever(a.index)
    qs = a.query or EXAMPLES
    for q, hits in zip(qs, r.search_many(qs, a.k, a.corpus)):
        show(q, hits)
