"""Chaîne RAG complète et interface en ligne de commande (personne B).

    question -> récupération des passages -> génération (LLM) -> vérification des citations -> affichage

Lancement :
    python rag.py                                      # mode interactif : poser plusieurs questions
    python rag.py -q "What is the FY2018 capital expenditure amount for 3M?"
    python rag.py -q "..." -k 3 --corpus financebench

Chaque question est enregistrée dans results/rag_runs.jsonl (question, passages, réponse,
citations), ce qui sert à remplir le tableau des tests.

Lien avec la partie de la personne A : src/generation/generate.py fournit
    generate(question: str, passages: list[dict]) -> dict
        {"answer": "texte de la réponse, avec citations entre crochets [FB_000123]",
         "cited_ids": ["FB_000123", ...],   # tous les identifiants cités, même inventés
         "abstained": False,                 # True si le modèle répond qu'il ne peut pas répondre
         "meta": {...}}                      # fournisseur, modèle, version du prompt, temps
Tant que ce module n'est pas présent, une réponse factice est utilisée pour tester la chaîne.
"""
import argparse
import importlib
import json
import textwrap
import time
from datetime import datetime

from citations import check_citations, describe, find_cited_ids
from common import DEFAULT_K, RESULTS
from retrieval import get_passage, retrieve

GENERATION_MODULES = ["src.generation.generate", "generation"]  # emplacements possibles du module de A


def _fake_generate(question, passages):
    top = passages[0]["passage_id"] if passages else None
    return {
        "answer": "[Réponse factice : le module de génération n'est pas encore branché.] "
                  + (f"Le passage le plus proche de la question est [{top}]." if top else ""),
        "cited_ids": [top] if top else [],
        "abstained": False,
        "meta": {"model": "aucun"},
    }


def _load_generator():
    """Charge generate() de la personne A. Si le module est absent, utilise la réponse factice.
    Si le module existe mais plante à l'import (bibliothèque manquante, clé d'API…), l'erreur
    est affichée au lieu d'être cachée."""
    for name in GENERATION_MODULES:
        try:
            return importlib.import_module(name).generate, f"{name}.generate"
        except ModuleNotFoundError as e:
            if e.name and (name == e.name or name.startswith(e.name + ".")):
                continue          # ce module n'existe pas : on essaie l'emplacement suivant
            raise                 # le module existe mais une de ses dépendances manque
    return _fake_generate, "réponse factice (module de génération absent)"


generate, GENERATOR = _load_generator()

WIDTH = 92


def answer(question: str, k: int = DEFAULT_K, corpus: str | None = None, log: bool = True) -> dict:
    """Exécute toute la chaîne pour une question et renvoie le résultat complet."""
    t0 = time.time()
    passages = retrieve(question, k=k, corpus=corpus)
    t1 = time.time()
    gen = generate(question, passages)
    t2 = time.time()
    cited = gen.get("cited_ids") or find_cited_ids(gen.get("answer", ""))
    check = check_citations(cited, passages)
    meta = gen.get("meta") or {}
    abstained = bool(gen.get("abstained", gen.get("insufficient", False)))
    result = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "question": question, "k": k, "corpus": corpus,
        "generator": GENERATOR, "model": meta.get("model", gen.get("model")), "meta": meta,
        "passages": passages,
        "answer": gen.get("answer", ""),
        "abstained": abstained,
        "cited_ids": cited, "check": check,
        "seconds": {"retrieval": round(t1 - t0, 2), "generation": round(t2 - t1, 2)},
    }
    if log:
        RESULTS.mkdir(exist_ok=True)
        light = {**result, "passages": [{x: p[x] for x in ("rank", "passage_id", "reference", "score")}
                                        for p in passages]}
        with open(RESULTS / "rag_runs.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(light, ensure_ascii=False) + "\n")
    return result


def show(result: dict) -> None:
    passages, check = result["passages"], result["check"]
    by_id = {p["passage_id"]: p for p in passages}
    print("\n" + "=" * WIDTH)
    print(f"QUESTION : {result['question']}")
    print("-" * WIDTH)
    print("RÉPONSE :")
    print(textwrap.indent(textwrap.fill(result["answer"], WIDTH - 2), "  "))
    if result.get("abstained"):
        print("  (le modèle s'abstient : il juge que les passages ne permettent pas de répondre)")

    print("-" * WIDTH)
    print("SOURCES CITÉES :")
    for pid in check["valid"]:
        p = by_id[pid]
        print(f"  [{p['rank']}] {p['reference']}   ({pid})")
    if not check["valid"]:
        print("  aucune")
    print(f"  Vérification : {describe(check, result.get('abstained', False))}")

    print("-" * WIDTH)
    print(f"PASSAGES TRANSMIS AU MODÈLE (k={result['k']}) — * = cité dans la réponse :")
    for p in passages:
        mark = "*" if p["passage_id"] in check["valid"] else " "
        print(f" {mark}[{p['rank']}] score {p['score']:.3f}  {p['reference']}   ({p['passage_id']})")
    s = result["seconds"]
    print(f"\n  Récupération {s['retrieval']} s · génération {s['generation']} s · modèle : {result['model']} ({result['generator']})")


def show_passage(p: dict) -> None:
    print("\n" + "-" * WIDTH)
    label = f"[{p['rank']}] " if p["rank"] else "[hors des passages transmis] "
    print(f"{label}{p['reference']}   ({p['passage_id']})   source : {p['source']}")
    print("-" * WIDTH)
    print(textwrap.fill(p["text"], WIDTH))


def browse(result: dict) -> None:
    """Permet de consulter le texte complet des passages, par leur numéro ou leur identifiant."""
    passages = result["passages"]
    while True:
        choice = input("\nNuméro ou identifiant d'un passage à lire (Entrée pour continuer) : ").strip()
        if not choice:
            return
        if choice.isdigit() and 1 <= int(choice) <= len(passages):
            show_passage(passages[int(choice) - 1])
            continue
        p = next((x for x in passages if x["passage_id"] == choice), None) or get_passage(choice)
        if p:
            show_passage(p)
        else:
            print("  Passage introuvable.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Poser une question au système RAG.")
    ap.add_argument("-q", "--question")
    ap.add_argument("-k", type=int, default=DEFAULT_K, help=f"passages transmis au modèle (défaut {DEFAULT_K})")
    ap.add_argument("--corpus", choices=["finqa", "financebench"], help="limiter la recherche à un corpus")
    ap.add_argument("--no-log", action="store_true", help="ne pas enregistrer dans results/rag_runs.jsonl")
    a = ap.parse_args()

    if a.question:
        show(answer(a.question, a.k, a.corpus, log=not a.no_log))
    else:
        print(f"Système RAG (générateur : {GENERATOR}). Question vide pour quitter.")
        while True:
            q = input("\nVotre question : ").strip()
            if not q:
                break
            res = answer(q, a.k, a.corpus, log=not a.no_log)
            show(res)
            browse(res)
