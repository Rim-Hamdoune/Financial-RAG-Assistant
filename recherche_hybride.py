"""Récupération hybride : recherche vectorielle + recherche dans le graphe (personne B, semaine 3).

Fonction utilisée par la chaîne :
    retrieve_hybride(question, k=5, corpus=None, fusion="filtre") -> (passages, trace)

  passages : liste de dictionnaires, même format que retrieval.retrieve(), plus
             "origine" ("vecteur", "graphe" ou "les deux") et "score_fusion"
  trace    : ce qui s'est passé (entités, rapports, relations exploitées, candidats,
             doublons supprimés...), pour l'interface et les traces de test

Déroulement :
  1. Recherche dans le graphe (recherche_graphe.py) : entités, rapports, relations, passages.
  2. Recherche vectorielle (index FAISS de la semaine 2, bge-small).
     - fusion "rrf"    : sur tout l'index, puis fusion avec la liste du graphe ;
     - fusion "filtre" : seulement dans les rapports trouvés par le graphe
                         (le graphe corrige l'entreprise et l'année, le vecteur classe les pages).
  3. Les passages du graphe sont classés par similarité avec la question
     (ils peuvent être nombreux : 37 en médiane).
  4. Fusion des deux listes par Reciprocal Rank Fusion (score = somme de 1 / (60 + rang)) :
     un passage trouvé par les deux recherches monte ; un même passage n'apparaît qu'une fois.
  5. Limite du contexte : k passages au plus, et MAX_MOTS mots au total
     (limite de Groq : 8 000 jetons par minute ; 1 600 mots ≈ 2 100 jetons).

Si le graphe ne trouve rien (FinQA, question sans entreprise), on retombe sur la
recherche vectorielle seule, comme en semaine 2.

Lancement :
    python recherche_hybride.py -q "What is the FY2018 capital expenditure amount for 3M?"
    python recherche_hybride.py --eval        (150 questions FinanceBench, 3 méthodes)
"""
import argparse
import time
from functools import lru_cache

import faiss
import numpy as np

from common import DEFAULT_K
from retrieval import _retriever, _to_passage
from recherche_graphe import RechercheGraphe

K_CANDIDATS = 10      # candidats pris dans chaque liste avant la fusion
RRF_C = 60            # constante habituelle de la Reciprocal Rank Fusion
MAX_MOTS = 1600       # taille maximale du contexte transmis au LLM
FUSIONS = ["filtre", "rrf"]


@lru_cache(maxsize=1)
def _graphe():
    return RechercheGraphe()


@lru_cache(maxsize=1)
def _position_par_id():
    """passage_id -> numéro de ligne dans l'index FAISS."""
    p = _retriever().passages
    return dict(zip(p["passage_id"], range(len(p))))


def _chercher_parmi(qvec, lignes, k):
    """Recherche vectorielle limitée à certaines lignes de l'index (filtre FAISS)."""
    r = _retriever()
    lignes = np.asarray(sorted(set(lignes)), dtype="int64")
    if len(lignes) == 0:
        return []
    params = faiss.SearchParameters(sel=faiss.IDSelectorBatch(lignes))
    scores, ids = r.index.search(qvec, min(k, len(lignes)), params=params)
    return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]


def _rrf(listes):
    """listes : {nom: [(ligne, score), ...]} -> [(ligne, score_rrf, {nom: rang})] triés."""
    fusion = {}
    for nom, liste in listes.items():
        for rang, (ligne, _) in enumerate(liste, 1):
            score, rangs = fusion.get(ligne, (0.0, {}))
            rangs[nom] = rang
            fusion[ligne] = (score + 1.0 / (RRF_C + rang), rangs)
    return sorted(((l, s, r) for l, (s, r) in fusion.items()), key=lambda x: -x[1])


def retrieve_hybride(question, k=DEFAULT_K, corpus=None, fusion="filtre"):
    t0 = time.perf_counter()
    r = _retriever()
    passages = r.passages
    qvec = r.encode([question])
    trace = {"methode": f"hybride ({fusion})", "k": k, "max_mots": MAX_MOTS}

    # 1. graphe (il ne couvre que FinanceBench)
    if corpus == "finqa":
        g = {"entites": {}, "rapports": [], "relations": [], "passage_ids": [],
             "raison": "le graphe ne couvre pas FinQA"}
    else:
        g = _graphe().chercher(question)
    trace.update(entites=g["entites"], rapports=g["rapports"], relations=g["relations"],
                 remarque_graphe=g["raison"])

    pos = _position_par_id()
    lignes_relations = [pos[p] for p in g["passage_ids"] if p in pos]
    lignes_rapports = np.flatnonzero(passages["doc_id"].isin(g["rapports"]).to_numpy()) \
        if g["rapports"] else []

    # 2. vecteur
    if fusion == "filtre" and len(lignes_rapports):
        liste_vecteur = _chercher_parmi(qvec, lignes_rapports, K_CANDIDATS)
        trace["vecteur"] = f"limité aux rapports du graphe ({len(lignes_rapports)} passages)"
    else:
        if corpus is None:
            s, i = r.index.search(qvec, K_CANDIDATS)
            liste_vecteur = [(int(a), float(b)) for a, b in zip(i[0], s[0]) if a >= 0]
        else:
            liste_vecteur = _chercher_parmi(
                qvec, np.flatnonzero((passages["corpus"] == corpus).to_numpy()), K_CANDIDATS)
        trace["vecteur"] = "tout l'index" if corpus is None else f"corpus {corpus}"

    # 3. passages du graphe, classés par similarité. En fusion "rrf", si le graphe n'a
    #    trouvé que des rapports (pas d'indicateur), on prend les passages de ces rapports.
    liste_graphe = _chercher_parmi(qvec, lignes_relations, K_CANDIDATS)
    if not liste_graphe and fusion == "rrf" and len(lignes_rapports):
        liste_graphe = _chercher_parmi(qvec, lignes_rapports, K_CANDIDATS)
    trace["candidats"] = {"vecteur": len(liste_vecteur), "graphe": len(liste_graphe),
                          "graphe_total": len(lignes_relations)}

    # 4. fusion (sans doublons)
    listes = {"vecteur": liste_vecteur}
    if liste_graphe:
        listes["graphe"] = liste_graphe
    fusionnes = _rrf(listes)
    trace["doublons_supprimes"] = len(liste_vecteur) + len(liste_graphe) - len(fusionnes)

    # 5. limite du contexte
    scores_vec = dict(liste_vecteur) | dict(liste_graphe)
    resultat, mots = [], 0
    for ligne, score_rrf, rangs in fusionnes:
        row = passages.iloc[ligne].to_dict()
        n = len(str(row["text"]).split())
        if len(resultat) >= k or (resultat and mots + n > MAX_MOTS):
            break
        mots += n
        p = _to_passage({**row, "score": scores_vec[ligne]}, len(resultat) + 1)
        p["origine"] = "les deux" if len(rangs) == 2 else next(iter(rangs))
        p["score_fusion"] = round(score_rrf, 5)
        resultat.append(p)
    trace["mots_contexte"] = mots
    trace["duree_s"] = round(time.perf_counter() - t0, 3)
    return resultat, trace


def retrieve_vectoriel(question, k=DEFAULT_K, corpus=None):
    """La recherche de référence (semaine 2), avec une trace au même format."""
    from retrieval import retrieve
    t0 = time.perf_counter()
    res = retrieve(question, k, corpus)
    for p in res:
        p["origine"] = "vecteur"
    return res, {"methode": "vectoriel", "k": k, "duree_s": round(time.perf_counter() - t0, 3)}


def evaluer(k=DEFAULT_K):
    import pandas as pd
    from common import DATA
    q = pd.read_json(DATA / "financebench" / "annotations" / "financebench_open_source.jsonl", lines=True)
    methodes = {"vectoriel": lambda x: retrieve_vectoriel(x, k)[0],
                **{f"hybride_{f}": (lambda x, f=f: retrieve_hybride(x, k, fusion=f)[0]) for f in FUSIONS}}
    p = _retriever().passages
    page_index = dict(zip(p["passage_id"], p["page"]))   # page du PDF (0-based), comme evidence_page_num
    lignes = []
    for nom, f in methodes.items():
        t0 = time.perf_counter()
        for r in q.itertuples(index=False):
            res = f(r.question)
            pages = {e["evidence_page_num"] for e in r.evidence}
            lignes.append({"methode": nom, "type": r.question_type,
                           "bon_rapport": any(p["doc_id"] == r.doc_name for p in res),
                           "bonne_page": any(p["doc_id"] == r.doc_name and page_index.get(p["passage_id"]) in pages
                                             for p in res)})
        print(f"  {nom:<16} {time.perf_counter() - t0:5.1f} s")
    df = pd.DataFrame(lignes)
    tab = (df.groupby("methode")[["bon_rapport", "bonne_page"]].mean() * 100).round(1)
    print(f"\n150 questions FinanceBench, top {k} (%)\n{tab.to_string()}")
    par_type = (df.groupby(["type", "methode"]).bonne_page.mean() * 100).round(1).unstack()
    print(f"\nBonne page par type de question (%)\n{par_type.to_string()}")
    from common import RESULTS
    RESULTS.mkdir(exist_ok=True)
    tab.to_csv(RESULTS / "hybride_financebench.csv", sep=";", encoding="utf-8-sig")
    print(f"\nenregistré : {RESULTS / 'hybride_financebench.csv'}")


def afficher(passages, trace):
    print(f"Méthode : {trace['methode']}  ({trace['duree_s']} s)")
    if trace.get("entites"):
        print("Entités :", {t: v for t, v in trace["entites"].items() if v})
        print("Rapports du graphe :", trace["rapports"])
        for rel in trace["relations"]:
            print(f"  relation : {rel['source']} -{rel['type']}-> {rel['cible']}  ({len(rel['passage_ids'])} passages)")
    if trace.get("remarque_graphe"):
        print("Remarque graphe :", trace["remarque_graphe"])
    if "candidats" in trace:
        print(f"Recherche vectorielle : {trace['vecteur']}")
        print(f"Candidats : {trace['candidats']}, doublons supprimés : {trace['doublons_supprimes']}, "
              f"contexte : {trace['mots_contexte']} mots")
    print()
    for p in passages:
        print(f"#{p['rank']}  [{p['origine']:<8}] {p['score']:.3f}  {p['passage_id']}  {p['reference']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Récupération hybride vecteur + graphe")
    ap.add_argument("-q", "--question", default="What is the FY2018 capital expenditure amount for 3M?")
    ap.add_argument("-k", type=int, default=DEFAULT_K)
    ap.add_argument("--fusion", choices=FUSIONS, default="filtre")
    ap.add_argument("--corpus", choices=["finqa", "financebench"])
    ap.add_argument("--eval", action="store_true")
    a = ap.parse_args()
    if a.eval:
        evaluer(a.k)
    else:
        afficher(*retrieve_vectoriel(a.question, a.k, a.corpus))
        print("\n" + "-" * 80)
        afficher(*retrieve_hybride(a.question, a.k, a.corpus, a.fusion))
