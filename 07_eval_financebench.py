"""Étape 7 : comparer les méthodes de recherche sur FinanceBench (sémantique, lexicale, hybride).

Pourquoi : sur FinQA, les questions recopient les mots des passages, ce qui avantage la recherche lexicale (BM25).
FinanceBench est plus réaliste : 150 questions écrites par des analystes, 32 620 passages issus de 84 rapports,
dont plusieurs rapports de la même entreprise. La méthode de recherche de la chaîne RAG est choisie sur les deux.

Ce que fait le script, pour chacune des 150 questions :
  1. cherche les 10 meilleurs passages FinanceBench avec chaque méthode :
       semantique : les vecteurs bge-small DÉJÀ présents dans l'index (index/), rien n'est recalculé ;
       lexicale   : BM25 sur les mots des passages ;
       hybride    : fusion des deux classements (Reciprocal Rank Fusion), comme dans 06_compare.py ;
  2. regarde à quel rang arrive un passage de la BONNE PAGE du BON RAPPORT (les preuves de la question) ;
     et, moins strict, à quel rang arrive un passage du BON RAPPORT (page quelconque).

Lancement : python 07_eval_financebench.py        (index commun déjà construit par 03_build_index.py)
Sorties   : results/comparaison_financebench.csv          un résumé par méthode
            results/financebench_recherche_detail.csv     le détail question par question
"""
import json
import time

import numpy as np
import pandas as pd

import methodes_recherche as mr
from common import DATA, INDEX_DIR, RESULTS
from search import Retriever

QUESTIONS = DATA / "financebench" / "annotations" / "financebench_open_source.jsonl"
KS = [1, 3, 5, 10]
K_FUSION = 50
METHODES = ["semantique", "lexicale", "hybride"]

# ---------------------------------------------------------------- données
questions = [json.loads(l) for l in open(QUESTIONS, encoding="utf-8")]
r = Retriever()                                     # charge index, passages et modèle (bge-small)
fb_mask = (r.passages["corpus"] == "financebench").to_numpy()
fb_idx = np.flatnonzero(fb_mask)                    # positions des passages FinanceBench dans l'index
fb = r.passages.iloc[fb_idx].reset_index(drop=True)
docs, pages = fb["doc_id"].to_numpy(), fb["page"].astype(int).to_numpy()
print(f"{len(questions)} questions, {len(fb)} passages FinanceBench, modèle {r.config['model']}")


# ---------------------------------------------------------------- les numéros de page des preuves
def calibrer() -> int:
    """Les preuves donnent un numéro de page : commence-t-il à 0 ou à 1, comme notre colonne `page` ?
    On cherche, pour quelques preuves, la page dont le texte ressemble le plus au texte de la preuve."""
    votes = {-1: 0, 0: 0, 1: 0}
    for q in questions[:40]:
        for e in q["evidence"]:
            sub = fb[fb["doc_id"] == e["doc_name"]]
            if sub.empty:
                continue
            mots = set(mr.tokens(e["evidence_text"]))
            meilleure = max(sub.itertuples(), key=lambda p: len(mots & set(mr.tokens(p.text))))
            d = int(meilleure.page) - int(e["evidence_page_num"])
            if d in votes:
                votes[d] += 1
    return max(votes, key=votes.get)


decalage = calibrer()
print(f"Numéro de page des preuves : décalage {decalage:+d} par rapport à la colonne page")
bonnes_pages = [{(e["doc_name"], int(e["evidence_page_num"]) + decalage) for e in q["evidence"]} for q in questions]
bons_docs = [{e["doc_name"] for e in q["evidence"]} for q in questions]
textes_q = [q["question"] for q in questions]


# ---------------------------------------------------------------- les trois méthodes
def semantique(k: int) -> np.ndarray:
    """Recherche dense avec les vecteurs déjà calculés : produit scalaire = cosinus (vecteurs normalisés)."""
    import faiss
    emb = np.load(INDEX_DIR / "embeddings.npy")[fb_idx]
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    return index.search(r.encode(textes_q), k)[1]


t0 = time.time()
bm25 = mr.BM25(fb["text"].tolist())
print(f"Index BM25 construit en {time.time() - t0:.0f} s")
classements = {}
classements["semantique"] = semantique(K_FUSION)
classements["lexicale"] = bm25.search(textes_q, K_FUSION)
classements["hybride"] = mr.rrf([classements["semantique"], classements["lexicale"]], K_FUSION)


# ---------------------------------------------------------------- évaluation
def premier_rang(ligne, bon) -> int | None:
    return next((i + 1 for i, idx in enumerate(ligne[:max(KS)]) if bon(int(idx))), None)


resume, detail = [], []
for m in METHODES:
    rangs_page, rangs_doc = [], []
    for qi, ligne in enumerate(classements[m]):
        rp = premier_rang(ligne, lambda i: (docs[i], pages[i]) in bonnes_pages[qi])
        rd = premier_rang(ligne, lambda i: docs[i] in bons_docs[qi])
        rangs_page.append(rp)
        rangs_doc.append(rd)
        detail.append({"methode": m, "question_id": questions[qi]["financebench_id"],
                       "type": questions[qi]["question_type"], "question": questions[qi]["question"],
                       "rapport_attendu": " | ".join(sorted(bons_docs[qi])),
                       "rang_bonne_page": rp, "rang_bon_rapport": rd,
                       "top3": " | ".join(f"{docs[int(i)]} p.{pages[int(i)] + 1}" for i in ligne[:3])})
    n = len(questions)
    ligne = {"methode": m, "questions": n}
    for k in KS:
        ligne[f"bonne_page@{k}_%"] = round(100 * sum(x is not None and x <= k for x in rangs_page) / n, 1)
    ligne["mrr@10_page"] = round(sum(1 / x for x in rangs_page if x) / n, 3)
    for k in KS:
        ligne[f"bon_rapport@{k}_%"] = round(100 * sum(x is not None and x <= k for x in rangs_doc) / n, 1)
    resume.append(ligne)

resume = pd.DataFrame(resume)
detail = pd.DataFrame(detail)
pd.set_option("display.width", 200)
print("\nRésultats sur les 150 questions FinanceBench")
print("  bonne_page@k  : un des k premiers passages est sur une page de preuve du bon rapport")
print("  bon_rapport@k : un des k premiers passages vient du bon rapport (page quelconque)\n")
print(resume.sort_values("bonne_page@5_%", ascending=False).to_string(index=False))

print("\nBonne page dans le top 5, par type de question :")
par_type = (detail.assign(ok=detail["rang_bonne_page"].le(5))
            .pivot_table(index="type", columns="methode", values="ok", aggfunc="mean") * 100).round(1)
print(par_type.to_string())

RESULTS.mkdir(exist_ok=True)
resume.to_csv(RESULTS / "comparaison_financebench.csv", index=False, sep=";", encoding="utf-8-sig")
detail.to_csv(RESULTS / "financebench_recherche_detail.csv", index=False, sep=";", encoding="utf-8-sig")
print(f"\nRésultats enregistrés : {RESULTS / 'comparaison_financebench.csv'}")
print(f"Détail par question  : {RESULTS / 'financebench_recherche_detail.csv'}")
