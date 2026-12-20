"""Variante corrective du RAG hybride (personne B, semaine 3).

Inspirée de Corrective RAG (CRAG, Yan et al., 2024), réalisée par prompts : les passages trouvés
sont jugés et, s'ils ne suffisent pas, la recherche est corrigée.

Juge et reformulation : fonctions de la personne A (src/generation/variante.py)
    juger(question, passages)    -> {"suffisant": bool, "raison": "...", "source": "heuristique" | "llm" | "mock"}
        contrôle GRATUIT d'abord (année ou entreprise de la question absentes des passages),
        appel au LLM seulement si ce contrôle ne tranche pas ;
    reformuler(question, raison, use_llm) -> nouvelle requête
Si ce module n'est pas encore installé, on utilise le juge provisoire de B (prompts_variante.py).

Fonctionnement (au plus 3 jugements, 2 recherches correctives, puis 1 génération) :

    recherche hybride (question)
        -> JUGE : suffisant ?
             oui                  -> GÉNÉRATION
             non, correction 1    -> requête reformulée PAR LE LLM -> recherche hybride
                                     -> fusion avec les passages précédents -> JUGE
             non, correction 2    -> requête reformulée SANS LLM (gratuite) -> recherche vectorielle
                                     SANS le filtre du graphe (au cas où le graphe a choisi le mauvais
                                     rapport) -> fusion -> JUGE
             toujours insuffisant -> pas de génération : réponse « informations insuffisantes »

Coût en requêtes Groq : 2 dans le cas normal (jugement + génération), 0 de plus si le contrôle
gratuit tranche, 5 au maximum (3 jugements + 1 reformulation + 1 génération).

Différences avec CRAG (à indiquer dans le rapport) :
  - CRAG entraîne un petit modèle évaluateur (T5) ; ici : un contrôle par règles + le LLM avec un prompt ;
  - CRAG complète par une recherche web ; ici on reste dans le corpus (requête reformulée,
    puis recherche sans le filtre du graphe) ;
  - CRAG filtre les passages phrase par phrase ; ici on garde des passages entiers et on fusionne
    les anciens et les nouveaux (utile pour les questions qui relient deux années).

Fonction appelée par rag_hybride.py :
    executer(question, k, corpus, generate) -> {"passages", "trace_recherche", "decisions", "generation"}
"""
import importlib
import json
import re
import time

from common import DEFAULT_K
from recherche_hybride import retrieve_hybride, retrieve_vectoriel

MAX_CORRECTIONS = 2
MESSAGE_INSUFFISANT = ("I cannot answer this from the provided passages. "
                       "(Variante corrective : informations insuffisantes après {n} recherche(s) ; {raison})")

try:                                    # fonctions de la personne A
    _A = importlib.import_module("src.generation.variante")
    JUGE = "personne A (src/generation/variante.py)"
except ModuleNotFoundError as e:
    if e.name != "src.generation.variante":
        raise                           # le module existe mais une de ses dépendances manque
    _A = None
    JUGE = "provisoire (prompts_variante.py)"


# ------------------------------------------------------------------ juge et reformulation
def juger(question, passages):
    """-> {"suffisant": bool, "raison": str, "source": str, "requete": str (juge provisoire seulement)}"""
    if _A is not None:
        return _A.juger(question, passages)
    return _juger_provisoire(question, passages)


def reformuler(question, raison, use_llm):
    if _A is not None:
        return _A.reformuler(question, raison, use_llm=use_llm)
    return question                     # le juge provisoire fournit déjà sa requête


def _juger_provisoire(question, passages):
    from src.generation import config
    if config.PROVIDER == "mock":
        return {"suffisant": True, "raison": "mock", "source": "mock", "requete": ""}
    from prompts_variante import JUGE_SYSTEM, juge_prompt
    from src.generation.llm_client import chat
    brut = chat([{"role": "system", "content": JUGE_SYSTEM},
                 {"role": "user", "content": juge_prompt(question, passages)}], max_tokens=700)
    m = re.search(r"\{.*\}", brut or "", flags=re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        d = {}
    v = str(d.get("verdict", "")).lower()
    if v not in ("suffisant", "partiel", "insuffisant"):
        return {"suffisant": True, "raison": "réponse du juge illisible : passages conservés", "source": "llm"}
    return {"suffisant": v == "suffisant", "raison": d.get("manque", ""), "source": "llm",
            "requete": d.get("requete", "")}


# ------------------------------------------------------------------ fusion des passages
def _fusionner(nouveaux, anciens, k):
    """Alterne nouveaux et anciens passages, sans doublon, k au plus : on garde ce qui a déjà été
    trouvé (une question sur 2017 ET 2018 a besoin des deux) tout en faisant place aux nouveaux."""
    res, vus = [], set()
    for i in range(max(len(nouveaux), len(anciens))):
        for liste in (nouveaux, anciens):
            if i < len(liste) and liste[i]["passage_id"] not in vus:
                vus.add(liste[i]["passage_id"])
                res.append(liste[i])
    res = res[:k]
    for i, p in enumerate(res, 1):
        p["rank"] = i
    return res


# ------------------------------------------------------------------ la boucle
def executer(question, k=DEFAULT_K, corpus=None, generate=None):
    decisions = []

    def noter(action, **infos):
        decisions.append({"etape": len(decisions) + 1, "action": action, **infos})

    t = time.perf_counter()
    passages, trace = retrieve_hybride(question, k, corpus)
    noter("recherche hybride", requete=question, passages=[p["passage_id"] for p in passages],
          duree_s=round(time.perf_counter() - t, 2))
    trace.update(recherches=1, juge=JUGE)

    corrections = 0
    while True:
        t = time.perf_counter()
        j = juger(question, passages)
        verdict = "suffisant" if j["suffisant"] else "insuffisant"
        noter("jugement", verdict=verdict, manque="" if j["suffisant"] else j.get("raison", ""),
              source=j.get("source", ""), duree_s=round(time.perf_counter() - t, 2))
        if j["suffisant"]:
            noter("arrêt : passages suffisants")
            break
        if corrections >= MAX_CORRECTIONS:
            noter(f"arrêt : nombre maximal de corrections atteint ({MAX_CORRECTIONS})", verdict_final="insuffisant")
            break

        corrections += 1
        t = time.perf_counter()
        if corrections == 1:      # requête reformulée par le LLM, recherche hybride
            requete = j.get("requete") or reformuler(question, j.get("raison", ""), use_llm=True)
            nouveaux, tr = retrieve_hybride(requete, k, corpus)
            action = "correction 1 : requête reformulée (LLM), recherche hybride"
        else:                     # requête reformulée sans LLM, recherche sans le filtre du graphe
            requete = j.get("requete") or reformuler(question, j.get("raison", ""), use_llm=False)
            nouveaux, tr = retrieve_vectoriel(requete, k, corpus)
            action = "correction 2 : requête reformulée (sans LLM), recherche vectorielle sur tout l'index"
        for p in nouveaux:
            p["origine"] = f"correction {corrections}"
        passages = _fusionner(nouveaux, passages, k)
        trace["recherches"] += 1
        trace.setdefault("relations", [])
        for rel in tr.get("relations", []):          # relations exploitées par les nouvelles recherches
            if rel not in trace["relations"]:
                trace["relations"].append(rel)
        noter(action, requete=requete, passages=[p["passage_id"] for p in passages],
              duree_s=round(time.perf_counter() - t, 2))

    # génération, ou réponse « insuffisant » sans appel au LLM
    if decisions[-1].get("verdict_final") == "insuffisant":
        raison = next((d["manque"] for d in reversed(decisions) if d.get("manque")), "non précisé")
        generation = {"answer": MESSAGE_INSUFFISANT.format(n=trace["recherches"], raison=raison),
                      "cited_ids": [], "abstained": True, "meta": {"model": "aucun (pas de génération)"}}
    else:
        generation = generate(question, passages) if generate else None
    trace["methode"] = "hybride + variante corrective"
    trace["corrections"] = corrections
    return {"passages": passages, "trace_recherche": trace, "decisions": decisions, "generation": generation}
