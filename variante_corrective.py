"""Variante corrective du RAG hybride (personne B, semaine 3).

Inspirée de Corrective RAG (CRAG, Yan et al., 2024), réalisée par prompts : un LLM juge
les passages trouvés et, s'ils ne suffisent pas, la recherche est corrigée.

Fonctionnement (au plus 3 recherches et 3 jugements, puis 1 génération) :

    recherche hybride (question)
        -> JUGE : suffisant / partiel / insuffisant (+ passages utiles, + requête reformulée)
             suffisant            -> on garde les passages utiles en tête -> GÉNÉRATION
             sinon, correction 1  -> recherche hybride avec la requête reformulée,
                                     fusion avec les passages utiles déjà trouvés -> JUGE
             sinon, correction 2  -> recherche vectorielle SANS le filtre du graphe
                                     (au cas où le graphe a choisi le mauvais rapport) -> JUGE
             toujours insuffisant -> pas de génération : réponse « informations insuffisantes »
             toujours partiel     -> génération avec les meilleurs passages, signalée comme partielle

Différences avec CRAG (à indiquer dans le rapport) :
  - CRAG entraîne un petit modèle évaluateur (T5) ; ici le juge est le LLM de génération + un prompt ;
  - CRAG complète par une recherche web ; ici on reste dans le corpus (requête reformulée,
    puis recherche sans le filtre du graphe) ;
  - CRAG découpe les passages en « bandes » et filtre phrase par phrase ; ici on garde ou
    écarte des passages entiers (champ passages_utiles).

Fonction appelée par rag_hybride.py :
    executer(question, k, corpus, generate) -> {"passages", "trace_recherche", "decisions", "generation"}
"""
import json
import re
import time

from common import DEFAULT_K
from prompts_variante import JUGE_SYSTEM, juge_prompt
from recherche_hybride import retrieve_hybride, retrieve_vectoriel

MAX_CORRECTIONS = 2          # nombre maximal de recherches correctives
JUGE_MAX_TOKENS = 700        # le modèle gpt-oss raisonne avant de répondre
VERDICTS = ("suffisant", "partiel", "insuffisant")
MESSAGE_INSUFFISANT = ("I cannot answer this from the provided passages. "
                       "(Variante corrective : informations insuffisantes après {n} recherche(s) ; manque : {manque})")


# ------------------------------------------------------------------ le juge
def _provider():
    from src.generation import config
    return config.PROVIDER


def _lire_json(texte):
    """Extrait le premier objet JSON de la réponse du juge ; None s'il est illisible."""
    m = re.search(r"\{.*\}", texte or "", flags=re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    v = str(d.get("verdict", "")).strip().lower()
    if v not in VERDICTS:
        return None
    return {"verdict": v,
            "passages_utiles": [str(x) for x in d.get("passages_utiles") or []],
            "manque": str(d.get("manque") or ""),
            "requete": str(d.get("requete") or "")}


def _juger_mock(question, passages, numero):
    """Faux juge (LLM_PROVIDER=mock), pour tester la boucle sans quota :
    insuffisant au 1er jugement, suffisant ensuite."""
    if numero == 1:
        return {"verdict": "insuffisant", "passages_utiles": [], "manque": "(test) chiffre absent",
                "requete": question + " cash flow statement"}
    return {"verdict": "suffisant", "passages_utiles": [p["passage_id"] for p in passages[:2]],
            "manque": "", "requete": ""}


def juger(question, passages, numero):
    if _provider() == "mock":
        return _juger_mock(question, passages, numero), "mock"
    from src.generation.llm_client import chat
    brut = chat([{"role": "system", "content": JUGE_SYSTEM},
                 {"role": "user", "content": juge_prompt(question, passages)}],
                max_tokens=JUGE_MAX_TOKENS)
    j = _lire_json(brut)
    if j is None:
        # jugement illisible : on ne boucle pas à l'aveugle, on garde les passages
        return {"verdict": "suffisant", "passages_utiles": [], "manque": "",
                "requete": "", "illisible": True}, brut
    return j, brut


# ------------------------------------------------------------------ outils
def _fusionner(utiles, nouveaux, k):
    """Passages utiles déjà trouvés en tête, puis les nouveaux, sans doublon, k au plus."""
    vus, res = set(), []
    for p in utiles + nouveaux:
        if p["passage_id"] not in vus:
            vus.add(p["passage_id"])
            res.append(p)
    res = res[:k]
    for i, p in enumerate(res, 1):
        p["rank"] = i
    return res


def _utiles(passages, ids):
    """Passages que le juge a déclarés utiles (marqués utile=True pour l'affichage)."""
    ids = set(ids)
    return [dict(p, utile=True) for p in passages if p["passage_id"] in ids]


# ------------------------------------------------------------------ la boucle
def executer(question, k=DEFAULT_K, corpus=None, generate=None):
    decisions = []
    t = time.perf_counter()
    passages, trace = retrieve_hybride(question, k, corpus)
    decisions.append({"etape": 1, "action": "recherche hybride", "requete": question,
                      "passages": [p["passage_id"] for p in passages],
                      "duree_s": round(time.perf_counter() - t, 2)})
    trace["recherches"] = 1

    corrections = 0
    while True:
        t = time.perf_counter()
        j, brut = juger(question, passages, corrections + 1)
        decisions.append({"etape": len(decisions) + 1, "action": "jugement", "verdict": j["verdict"],
                          "passages_utiles": j["passages_utiles"], "manque": j["manque"],
                          "requete_proposee": j["requete"], "illisible": j.get("illisible", False),
                          "duree_s": round(time.perf_counter() - t, 2)})
        utiles = _utiles(passages, j["passages_utiles"])

        if j["verdict"] == "suffisant":
            passages = _fusionner(utiles, passages, k)
            decisions.append({"etape": len(decisions) + 1, "action": "arrêt : passages suffisants"})
            break
        if corrections >= MAX_CORRECTIONS:
            decisions.append({"etape": len(decisions) + 1,
                              "action": f"arrêt : nombre maximal de corrections atteint ({MAX_CORRECTIONS})",
                              "verdict_final": j["verdict"]})
            passages = _fusionner(utiles, passages, k)
            break

        corrections += 1
        requete = j["requete"].strip() or question
        t = time.perf_counter()
        if corrections == 1:      # correction 1 : requête reformulée, toujours en hybride
            nouveaux, tr = retrieve_hybride(requete, k, corpus)
            action = "correction 1 : recherche hybride avec la requête reformulée"
        else:                     # correction 2 : sans le filtre du graphe
            nouveaux, tr = retrieve_vectoriel(requete, k, corpus)
            action = "correction 2 : recherche vectorielle sur tout l'index (sans filtre du graphe)"
        for p in nouveaux:
            p["origine"] = f"correction {corrections}"
        passages = _fusionner(utiles, nouveaux, k)
        trace["recherches"] += 1
        trace.setdefault("relations", [])
        for rel in tr.get("relations", []):        # relations exploitées par les nouvelles recherches
            if rel not in trace["relations"]:
                trace["relations"].append(rel)
        decisions.append({"etape": len(decisions) + 1, "action": action, "requete": requete,
                          "passages": [p["passage_id"] for p in passages],
                          "duree_s": round(time.perf_counter() - t, 2)})

    # génération, ou réponse « insuffisant » sans appel au LLM
    final = decisions[-1].get("verdict_final", "suffisant")
    if final == "insuffisant":
        manque = next((d["manque"] for d in reversed(decisions) if d.get("manque")), "non précisé")
        generation = {"answer": MESSAGE_INSUFFISANT.format(n=trace["recherches"], manque=manque),
                      "cited_ids": [], "abstained": True, "meta": {"model": "aucun (pas de génération)"}}
    else:
        generation = generate(question, passages) if generate else None
        if generation is not None and final == "partiel":
            generation.setdefault("meta", {})["partiel"] = True
            generation["answer"] += "\n(Variante corrective : informations partielles, réponse à vérifier.)"
    trace["methode"] = "hybride + variante corrective"
    trace["corrections"] = corrections
    return {"passages": passages, "trace_recherche": trace, "decisions": decisions, "generation": generation}
