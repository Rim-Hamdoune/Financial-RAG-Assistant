"""Chaîne RAG à 3 configurations, avec traces (personne B, semaine 3).

    question -> récupération (selon la configuration) -> génération (LLM, generate() de A)
             -> vérification des citations -> trace enregistrée

Configurations (même corpus, même index, même LLM, même prompt) :
    vectoriel         le RAG de référence de la semaine 2 (retrieval.retrieve)
    hybride           vecteur + graphe, fusion "filtre" (recherche_hybride.retrieve_hybride)
    hybride_variante  hybride + variante corrective (variante_corrective.py)

Fonction utilisée par l'interface :
    repondre(question, config="hybride", k=5, corpus=None, log=True) -> dict

Chaque appel est enregistré dans results/traces/traces.jsonl : configuration, recherches,
entités et relations du graphe, passages sélectionnés, décisions de la variante,
réponse, vérification des citations, temps de chaque étape, éventuelle erreur.

Lancement :
    python rag_hybride.py -q "What is the FY2018 capital expenditure amount for 3M?"
    python rag_hybride.py -q "..." --config vectoriel
    python rag_hybride.py -q "..." --toutes          # les 3 configurations à la suite
Pour tester sans consommer le quota Groq : $env:LLM_PROVIDER="mock" avant la commande.
"""
import argparse
import json
import textwrap
import time
import traceback
from datetime import datetime

from citations import check_citations, describe, find_cited_ids
from common import DEFAULT_K, RESULTS
from rag import GENERATOR, generate
from recherche_hybride import retrieve_hybride, retrieve_vectoriel

CONFIGS = ["vectoriel", "hybride", "hybride_variante"]
TRACES = RESULTS / "traces" / "traces.jsonl"
WIDTH = 92


def _recuperer(question, config, k, corpus):
    """Renvoie (passages, trace_recherche, decisions_variante, generation_deja_faite)."""
    if config == "vectoriel":
        return (*retrieve_vectoriel(question, k, corpus), None, None)
    if config == "hybride":
        return (*retrieve_hybride(question, k, corpus), None, None)
    if config == "hybride_variante":
        try:
            import variante_corrective
        except ModuleNotFoundError as e:
            if e.name != "variante_corrective":
                raise
            raise RuntimeError("La variante corrective n'est pas encore installée (variante_corrective.py).")
        v = variante_corrective.executer(question, k, corpus, generate)
        return v["passages"], v["trace_recherche"], v["decisions"], v.get("generation")
    raise ValueError(f"configuration inconnue : {config} (choix : {CONFIGS})")


def repondre(question, config="hybride", k=DEFAULT_K, corpus=None, log=True):
    """Exécute toute la chaîne pour une configuration. Ne lève pas d'exception :
    en cas de problème, le champ "erreur" est rempli (pour l'interface)."""
    t0 = time.perf_counter()
    res = {"time": datetime.now().isoformat(timespec="seconds"), "config": config,
           "question": question, "k": k, "corpus": corpus, "generator": GENERATOR,
           "passages": [], "recherche": {}, "decisions": None, "answer": "", "abstained": False,
           "cited_ids": [], "check": None, "model": None, "meta": {}, "secondes": {}, "erreur": None}
    try:
        passages, trace, decisions, gen = _recuperer(question, config, k, corpus)
        t1 = time.perf_counter()
        res.update(passages=passages, recherche=trace, decisions=decisions)
        if gen is None:
            gen = generate(question, passages)
            t_gen = time.perf_counter() - t1
            t_rec = t1 - t0
        else:                                   # la variante a déjà généré la réponse
            t_gen = float((gen.get("meta") or {}).get("latency_s") or 0)
            t_rec = t1 - t0 - t_gen
        meta = gen.get("meta") or {}
        cited = gen.get("cited_ids") or find_cited_ids(gen.get("answer", ""))
        res.update(answer=gen.get("answer", ""), abstained=bool(gen.get("abstained", False)),
                   cited_ids=cited, check=check_citations(cited, passages),
                   model=meta.get("model"), meta=meta,
                   secondes={"recuperation": round(t_rec, 2), "generation": round(t_gen, 2)})
        if decisions:                           # temps passé à juger (inclus dans la récupération)
            res["secondes"]["jugements"] = round(sum(d.get("duree_s", 0) for d in decisions
                                                     if d["action"] == "jugement"), 2)
    except Exception as e:                      # quota Groq, clé absente, index absent...
        res["erreur"] = f"{type(e).__name__} : {e}"
        res["traceback"] = traceback.format_exc(limit=3)
    res["secondes"]["total"] = round(time.perf_counter() - t0, 2)
    if log:
        enregistrer(res)
    return res


def enregistrer(res):
    """Ajoute une ligne à results/traces/traces.jsonl (passages sans leur texte complet)."""
    TRACES.parent.mkdir(parents=True, exist_ok=True)
    leger = {**res, "passages": [{x: p.get(x) for x in ("rank", "passage_id", "reference", "origine", "utile", "score")}
                                 for p in res["passages"]]}
    leger.pop("traceback", None)
    with open(TRACES, "a", encoding="utf-8") as f:
        f.write(json.dumps(leger, ensure_ascii=False, default=str) + "\n")


def afficher(res):
    print("\n" + "=" * WIDTH)
    print(f"[{res['config']}]  QUESTION : {res['question']}")
    print("-" * WIDTH)
    if res["erreur"]:
        print(f"ERREUR : {res['erreur']}")
        return
    tr = res["recherche"] or {}
    if tr.get("entites"):
        print("Graphe : entités", {t: v for t, v in tr["entites"].items() if v}, "| rapports", tr.get("rapports"))
        for rel in tr.get("relations", []):
            print(f"   relation exploitée : {rel['source']} -{rel['type']}-> {rel['cible']}")
    if tr.get("remarque_graphe"):
        print("Graphe :", tr["remarque_graphe"])
    if res["decisions"]:
        print("Variante :")
        for d in res["decisions"]:
            ligne = f"   {d['etape']}. {d['action']}"
            if "verdict" in d:
                ligne += f" -> {d['verdict'].upper()}"
                if d.get("manque"):
                    ligne += f" (manque : {d['manque']})"
                if d.get("source") == "heuristique":
                    ligne += " [contrôle gratuit, sans LLM]"
            if d.get("requete") and d["action"] != "recherche hybride":
                ligne += f"\n      requête : {d['requete']}"
            print(ligne)
    print("RÉPONSE :")
    print(textwrap.indent(textwrap.fill(res["answer"], WIDTH - 2), "  "))
    check = res["check"]
    print(f"  Vérification : {describe(check, res['abstained'])}")
    print("PASSAGES (* = cité) :")
    for p in res["passages"]:
        mark = "*" if p["passage_id"] in check["valid"] else " "
        origine = p.get("origine", "") + (" (utile)" if p.get("utile") else "")
        print(f" {mark}[{p['rank']}] {origine:<14} {p['score']:.3f}  {p['reference']}  ({p['passage_id']})")
    s = res["secondes"]
    jug = f" (dont jugements {s['jugements']} s)" if "jugements" in s else ""
    print(f"  Temps : récupération {s.get('recuperation')} s{jug}, génération {s.get('generation')} s, "
          f"total {s['total']} s · {res['meta'].get('provider', '')} {res['model']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Chaîne RAG à 3 configurations")
    ap.add_argument("-q", "--question", default="What is the FY2018 capital expenditure amount for 3M?")
    ap.add_argument("--config", choices=CONFIGS, default="hybride")
    ap.add_argument("--toutes", action="store_true", help="lancer les 3 configurations")
    ap.add_argument("-k", type=int, default=DEFAULT_K)
    ap.add_argument("--corpus", choices=["finqa", "financebench"])
    ap.add_argument("--no-log", action="store_true")
    a = ap.parse_args()
    for c in (CONFIGS if a.toutes else [a.config]):
        afficher(repondre(a.question, c, a.k, a.corpus, log=not a.no_log))
    if not a.no_log:
        print(f"\nTraces enregistrées dans {TRACES}")
