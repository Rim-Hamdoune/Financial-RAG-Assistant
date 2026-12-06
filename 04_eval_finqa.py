"""Étape 5 : mesurer la recherche sur FinQA grâce aux qrels, et préparer les tests.

Pour chaque question, on regarde si un passage jugé pertinent (qrels) apparaît
dans les k premiers résultats.

Lancement : python 04_eval_finqa.py            (200 questions tirées au hasard)
            python 04_eval_finqa.py --n 0      (toutes les questions)
Sorties   : métriques à l'écran + processed/finqa_tests.csv
            (question, passages attendus, passages retrouvés, trouvé ?)
            -> choisir 2 lignes parlantes (1 réussite, 1 échec) pour le tableau des 5 tests.
"""
import argparse

import pandas as pd

from common import (FINQA_DIR, PROCESSED, QREL_CID, QREL_QID, QREL_SCORE,
                    QUERY_ID, QUERY_TEXT, pick)
from search import Retriever

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=200, help="nb de questions (0 = toutes)")
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()

queries = pd.read_parquet(FINQA_DIR / "queries.parquet")
qrels = pd.read_parquet(FINQA_DIR / "qrels.parquet")
qid, qtext = pick(queries, QUERY_ID, "id"), pick(queries, QUERY_TEXT, "texte")
r_qid, r_cid = pick(qrels, QREL_QID, "qid"), pick(qrels, QREL_CID, "cid")
if any(c in qrels.columns for c in QREL_SCORE):
    qrels = qrels[qrels[pick(qrels, QREL_SCORE, "score")] > 0]

relevant = qrels.groupby(qrels[r_qid].astype(str))[r_cid].apply(lambda s: set(map(str, s)))
queries = queries[queries[qid].astype(str).isin(relevant.index)]
if a.n:
    queries = queries.sample(min(a.n, len(queries)), random_state=a.seed)

r = Retriever()
K = 10
results = r.search_many(queries[qtext].tolist(), k=K, corpus="finqa")

rows, hit_at = [], {1: 0, 3: 0, 10: 0}
mrr = 0.0
for (_, q), hits in zip(queries.iterrows(), results):
    expected = relevant[str(q[qid])]
    found = hits["orig_id"].drop_duplicates().tolist()   # un document redécoupé ne compte qu'une fois
    rank = next((i + 1 for i, d in enumerate(found) if d in expected), None)
    for k in hit_at:
        hit_at[k] += rank is not None and rank <= k
    mrr += 1 / rank if rank else 0
    rows.append({"query_id": q[qid], "question": q[qtext],
                 "attendus": " | ".join(sorted(expected)),
                 "retrouves_top3": " | ".join(found[:3]),
                 "rang_premier_pertinent": rank,
                 "trouve_top3": bool(rank and rank <= 3),
                 "extrait_top1": hits["text"].iloc[0][:300] if len(hits) else ""})

n = len(rows)
print(f"\nÉvaluation sur {n} questions FinQA (modèle : {r.config['model']})")
for k, v in hit_at.items():
    print(f"  Recall@{k:<2} : {v / n:.1%}")
print(f"  MRR@10    : {mrr / n:.3f}")

PROCESSED.mkdir(exist_ok=True)
# sep=";" + utf-8-sig : ouverture directe en colonnes dans Excel en français, accents compris
pd.DataFrame(rows).to_csv(PROCESSED / "finqa_tests.csv", index=False, sep=";", encoding="utf-8-sig")
print(f"Détail par question : {PROCESSED / 'finqa_tests.csv'}")