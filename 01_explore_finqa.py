"""Étape 1 : découvrir FinQA (structure, tailles, qualité).

Lancement : python 01_explore_finqa.py
Lire la sortie avant la suite : elle sert pour l'inventaire et le contrôle qualité.
"""
import pandas as pd

from common import (CORPUS_ID, CORPUS_TEXT, FINQA_DIR, QREL_CID, QREL_QID,
                    QUERY_ID, QUERY_TEXT, pick)

pd.set_option("display.width", 160)

frames = {}
for name in ["corpus", "queries", "qrels"]:
    df = pd.read_parquet(FINQA_DIR / f"{name}.parquet")
    frames[name] = df
    print(f"\n=== {name}.parquet : {len(df)} lignes ===")
    print(df.dtypes.to_string())
    print(df.head(3).to_string(max_colwidth=100))

corpus, queries, qrels = frames["corpus"], frames["queries"], frames["qrels"]
cid, ctext = pick(corpus, CORPUS_ID, "id corpus"), pick(corpus, CORPUS_TEXT, "texte corpus")
qid, qtext = pick(queries, QUERY_ID, "id requête"), pick(queries, QUERY_TEXT, "texte requête")
r_qid, r_cid = pick(qrels, QREL_QID, "qrels query"), pick(qrels, QREL_CID, "qrels corpus")

print("\n=== Contrôle qualité du corpus ===")
words = corpus[ctext].fillna("").str.split().str.len()
print("Longueur des passages (mots) :")
print(words.describe(percentiles=[.5, .9, .99]).round(0).to_string())
print(f"Passages > 350 mots (risque de troncature par le modèle) : {(words > 350).sum()}")
print(f"Textes vides : {(words == 0).sum()}")
print(f"Identifiants en double : {corpus[cid].duplicated().sum()}")
print(f"Textes en double : {corpus[ctext].duplicated().sum()}")
n_tables = corpus[ctext].str.contains("|", regex=False).sum()
print(f"Passages contenant un tableau (présence de '|') : {n_tables}")

print("\n=== Requêtes et jugements de pertinence ===")
print(f"Requêtes : {len(queries)} | avec au moins un qrel : {qrels[r_qid].nunique()}")
print(f"Passages pertinents par requête :\n{qrels.groupby(r_qid).size().describe().round(2).to_string()}")
unknown = ~qrels[r_cid].isin(corpus[cid])
print(f"qrels pointant vers un id absent du corpus : {unknown.sum()}")

print("\n=== Deux passages complets (vérification à l'œil) ===")
for _, row in corpus.sample(2, random_state=0).iterrows():
    print(f"\n--- {row[cid]} ---\n{row[ctext][:1500]}")

print("\n=== Trois requêtes ===")
for _, row in queries.head(3).iterrows():
    print(f"- [{row[qid]}] {row[qtext]}")
