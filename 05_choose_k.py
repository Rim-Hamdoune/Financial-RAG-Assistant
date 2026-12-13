"""Choix du nombre k de passages transmis au LLM (personne B, sur FinQA).

Pour chaque valeur de k, on mesure sur les questions FinQA :
  - le taux de réussite : part des questions dont au moins un morceau du bon extrait
    figure parmi les k passages envoyés au LLM (on compte ici les passages tels qu'ils
    sont transmis, sans regrouper les fenêtres d'un même extrait, contrairement à 04) ;
  - la longueur du contexte : nombre moyen de mots que ces k passages ajoutent au prompt.

Deux situations sont comparées :
  - « FinQA seul »  : la recherche est limitée aux passages FinQA ;
  - « index commun » : la recherche porte sur FinQA + FinanceBench, comme dans la chaîne réelle.
    Si le taux baisse, c'est que des passages FinanceBench prennent la place des bons passages.

Lancement : python 05_choose_k.py            (toutes les questions)
            python 05_choose_k.py --n 300    (échantillon, plus rapide)
Sortie    : results/choix_k_finqa.csv
"""
import argparse

import pandas as pd

from common import (FINQA_DIR, QREL_CID, QREL_QID, QREL_SCORE, QUERY_ID,
                    QUERY_TEXT, RESULTS, pick)
from search import Retriever

KS = [1, 3, 5, 8, 10]

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=0, help="nb de questions (0 = toutes)")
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
has_fb = (r.passages["corpus"] == "financebench").any()
settings = {"FinQA seul": "finqa"}
if has_fb:
    settings["index commun"] = None
else:
    print("(L'index ne contient pas encore FinanceBench : seule la situation « FinQA seul » est mesurée.)")

rows = []
for label, corpus in settings.items():
    results = r.search_many(queries[qtext].tolist(), k=max(KS), corpus=corpus)
    for k in KS:
        hits, words, foreign = 0, 0, 0
        for (_, q), res in zip(queries.iterrows(), results):
            top = res.head(k)
            expected = relevant[str(q[qid])]
            hits += top["orig_id"].astype(str).isin(expected).any() if "orig_id" in top else 0
            words += top["text"].str.split().str.len().sum()
            foreign += (top["corpus"] != "finqa").sum()
        n = len(queries)
        rows.append({"recherche": label, "k": k,
                     "bon_passage_transmis_%": round(100 * hits / n, 1),
                     "mots_de_contexte_moyens": round(words / n),
                     "passages_financebench_moyens": round(foreign / n, 2)})

table = pd.DataFrame(rows)
print(f"\nChoix de k sur {len(queries)} questions FinQA (modèle : {r.config['model']})\n")
print(table.to_string(index=False))
print("\nLecture : on cherche le plus petit k au-delà duquel le taux de réussite ne gagne presque plus,")
print("car chaque passage en plus allonge le prompt (et donc le temps de réponse du LLM).")
RESULTS.mkdir(exist_ok=True)
table.to_csv(RESULTS / "choix_k_finqa.csv", index=False, sep=";", encoding="utf-8-sig")
print(f"\nTableau enregistré : {RESULTS / 'choix_k_finqa.csv'}")
