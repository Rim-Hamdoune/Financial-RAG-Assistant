"""Explorer les questions FinQA pour choisir ses questions d'évaluation (personne B, semaine 4).

Affiche des questions FinQA avec leur extrait pertinent (qrels) découpé en passages, pour lire la
réponse et noter les identifiants des passages justificatifs (finqa::000000025::c2, ...).

Lancement :
    python explorer_finqa.py                       # 8 questions au hasard
    python explorer_finqa.py --mot change          # questions qui contiennent un mot (calcul, multi)
    python explorer_finqa.py --id 00025            # une question précise, passages en entier
    python explorer_finqa.py --n 15 --graine 3     # autre tirage
Les questions déjà utilisées (réglage, semaines 1 à 3) sont signalées.
"""
import argparse
import json
import textwrap

import pandas as pd

from common import FINQA_DIR, FINQA_PASSAGES, ROOT

DEJA_UTILISEES = {"00000", "00025"}          # Entergy 2015, Alpharetta / Charlotte (semaines 1 à 3)


def charger():
    q = pd.read_parquet(FINQA_DIR / "queries.parquet").rename(columns={"id": "query_id", "text": "question"})
    r = pd.read_parquet(FINQA_DIR / "qrels.parquet").rename(columns={"query-id": "query_id", "corpus-id": "doc_id"})
    p = pd.read_parquet(FINQA_PASSAGES)
    return q.merge(r[["query_id", "doc_id"]], on="query_id"), p


def afficher(ligne, p, complet):
    print("=" * 100)
    marque = "   [déjà utilisée : à éviter]" if ligne.query_id in DEJA_UTILISEES else ""
    print(f"Question {ligne.query_id} : {ligne.question}{marque}")
    print(f"Extrait pertinent : {ligne.doc_id}")
    for r in p[p.doc_id == ligne.doc_id].itertuples(index=False):
        texte = r.text if complet else (r.text[:420] + (" …" if len(r.text) > 420 else ""))
        print(f"\n  [{r.passage_id}]  {r.position}")
        print(textwrap.indent(textwrap.fill(texte, 96), "    "))
    print()


def main():
    ap = argparse.ArgumentParser(description="Explorer les questions FinQA")
    ap.add_argument("--id", help="identifiant d'une question (ex. 00025)")
    ap.add_argument("--mot", help="mot à chercher dans la question (ex. change, percentage, average)")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--graine", type=int, default=0)
    a = ap.parse_args()
    q, p = charger()
    if a.id:
        sel = q[q.query_id == a.id.zfill(5)]
        if sel.empty:
            print("Identifiant inconnu.")
        for l in sel.itertuples(index=False):
            afficher(l, p, complet=True)
            print("Pour le fichier de questions :")
            print(json.dumps({"question": l.question, "corpus": "finqa", "documents": [l.doc_id], "pages": {},
                              "passages_justificatifs": ["<identifiants des passages qui contiennent la réponse>"]},
                             ensure_ascii=False))
        return
    if a.mot:
        q = q[q.question.str.contains(a.mot, case=False)]
    q = q[~q.query_id.isin(DEJA_UTILISEES)]
    print(f"{len(q)} questions correspondantes ; tirage de {min(a.n, len(q))}.\n")
    for l in q.sample(min(a.n, len(q)), random_state=a.graine).itertuples(index=False):
        afficher(l, p, complet=False)


if __name__ == "__main__":
    main()