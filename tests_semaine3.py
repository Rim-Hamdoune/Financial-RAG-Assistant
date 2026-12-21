"""Série de tests de la semaine 3 (personne B) : les questions de questions_test.json
sur les 3 configurations (vectoriel, hybride, hybride + variante corrective).

Pour chaque question et chaque configuration :
  - la chaîne complète est lancée (rag_hybride.repondre), et sa trace est ajoutée à
    results/traces/traces.jsonl ;
  - on mesure : comportement attendu (réponse ou abstention), citations valides,
    rapports attendus retrouvés, bonne page, nombre de corrections, requêtes Groq, temps.

Sorties :
  results/tests_semaine3.csv   une ligne par (question, configuration), avec la réponse complète
                               et une colonne correct_manuel à remplir (1 / 0) après lecture
  results/tests_semaine3.md    tableaux de synthèse, à reprendre dans l'état d'avancement

Coût : environ 35 requêtes Groq pour 9 questions (60 au pire). Si le quota est atteint en
cours de route, relancer plus tard la même commande : les cas déjà réussis sont sautés.

Lancement :
    python tests_semaine3.py                     # tout
    python tests_semaine3.py --questions Q1 M1   # seulement certaines questions
    python tests_semaine3.py --configs hybride   # seulement certaines configurations
    python tests_semaine3.py --rapport           # refaire seulement les tableaux (0 requête)
    python tests_semaine3.py --reset             # tout recommencer
"""
import argparse
import json
import time

import pandas as pd

from common import RESULTS, ROOT

QUESTIONS = ROOT / "questions_test.json"
SORTIE_CSV = RESULTS / "tests_semaine3.csv"
SORTIE_MD = RESULTS / "tests_semaine3.md"
CONFIGS = ["vectoriel", "hybride", "hybride_variante"]
PAUSE_S = 6          # entre deux cas : Groq gratuit = 10 requêtes par minute


def requetes_llm(res):
    """Nombre (approximatif) de requêtes Groq utilisées par un cas."""
    n = 0 if (res["meta"] or {}).get("model", "").startswith("aucun") else 1      # génération
    for d in res["decisions"] or []:
        if d["action"] == "jugement" and d.get("source") == "llm":
            n += 1
        if d["action"].startswith("correction 1"):
            n += 1                                                                # reformulation par le LLM
    return n


def evaluer(q, res, pages_de):
    docs = {p["doc_id"] for p in res["passages"]}
    attendus = q["documents"]
    ligne = {
        "id": q["id"], "categorie": q["categorie"], "config": res["config"], "question": q["question"],
        "attendu": q["attendu"],
        "obtenu": "erreur" if res["erreur"] else ("abstain" if res["abstained"] else "answer"),
        "comportement_ok": int(not res["erreur"] and res["abstained"] == (q["attendu"] == "abstain")),
        # citations valides : aucune citation inventée, et au moins une citation si le système répond
        "citations_ok": int(bool(res["check"]) and (bool(res["check"].get("ok"))
                                                    or (res["abstained"] and not res["check"].get("invented")))),
        "n_citations": len((res["check"] or {}).get("valid", [])),
        "rapports_trouves": f"{sum(d in docs for d in attendus)}/{len(attendus)}" if attendus else "",
        "tous_rapports": int(all(d in docs for d in attendus)) if attendus else "",
        "bonne_page": "",
        "corrections": (res["recherche"] or {}).get("corrections", ""),
        "requetes_llm": requetes_llm(res) if not res["erreur"] else "",
        "secondes": res["secondes"].get("total"),
        "reponse": res["answer"], "reponse_attendue": q["reponse_attendue"],
        "passages": " | ".join(f"{p['passage_id']} ({p.get('origine', '')})" for p in res["passages"]),
        "erreur": res["erreur"] or "", "correct_manuel": "",
    }
    if q["pages"]:
        trouvees = {pages_de.get(p["passage_id"]) for p in res["passages"]}
        ligne["bonne_page"] = int(any((d, pg) in trouvees for d, pgs in q["pages"].items() for pg in pgs))
    return ligne


def rapport(df):
    """Tableaux de synthèse en Markdown."""
    ok = df[df.erreur == ""]
    lignes = ["# Tests de la semaine 3 : 3 configurations", "",
              f"{df.id.nunique()} questions × {df.config.nunique()} configurations ; "
              f"même index, même LLM, même prompt. Traces : results/traces/traces.jsonl.", "",
              "## Synthèse par configuration", "",
              "| Configuration | Comportement attendu | Citations valides | Tous les rapports attendus | Bonne page | Corrections | Requêtes Groq | Temps moyen |",
              "|---|---|---|---|---|---|---|---|"]
    for c in CONFIGS:
        s = ok[ok.config == c]
        if s.empty:
            continue
        tr = s[s.tous_rapports != ""].tous_rapports.astype(int)
        bp = s[s.bonne_page != ""].bonne_page.astype(int)
        corr = pd.to_numeric(s.corrections, errors="coerce").fillna(0)
        lignes.append(f"| {c} | {s.comportement_ok.sum()}/{len(s)} | {s.citations_ok.sum()}/{len(s)} | "
                      f"{tr.sum()}/{len(tr)} | {bp.sum()}/{len(bp)} | {int(corr.sum())} | "
                      f"{int(pd.to_numeric(s.requetes_llm).sum())} | {s.secondes.mean():.1f} s |")
    lignes += ["", "## Détail par question (réponse ou abstention ; ✓ = comportement attendu)", "",
               "| Question | Catégorie | Attendu | " + " | ".join(CONFIGS) + " |",
               "|---|---|---|" + "---|" * len(CONFIGS)]
    for qid, s in df.groupby("id", sort=False):
        cellules = []
        for c in CONFIGS:
            r = s[s.config == c]
            if r.empty:
                cellules.append("–")
                continue
            r = r.iloc[0]
            marque = "✓" if r.comportement_ok else "✗"
            extra = f", {r.rapports_trouves} rapports" if r.rapports_trouves else ""
            extra += ", bonne page" if r.bonne_page == 1 else ""
            cellules.append(f"{marque} {r.obtenu}{extra}")
        lignes.append(f"| {qid} | {s.iloc[0].categorie} | {s.iloc[0].attendu} | " + " | ".join(cellules) + " |")
    if (df.erreur != "").any():
        lignes += ["", "## Erreurs", ""] + [f"- {r.id} / {r.config} : {r.erreur}" for r in df[df.erreur != ""].itertuples()]
    lignes += ["", "## Réponses", ""]
    for r in df.itertuples():
        lignes.append(f"**{r.id} – {r.config}** : {str(r.reponse).strip()[:400]}  ")
        lignes.append(f"*attendu : {r.reponse_attendue}*")
        lignes.append("")
    SORTIE_MD.write_text("\n".join(lignes), encoding="utf-8")
    return "\n".join(lignes[:lignes.index("## Réponses")])


def main():
    ap = argparse.ArgumentParser(description="Série de tests de la semaine 3")
    ap.add_argument("--questions", nargs="*")
    ap.add_argument("--configs", nargs="*", choices=CONFIGS, default=CONFIGS)
    ap.add_argument("--rapport", action="store_true", help="refaire seulement les tableaux")
    ap.add_argument("--reset", action="store_true", help="ignorer les résultats précédents")
    a = ap.parse_args()

    RESULTS.mkdir(exist_ok=True)
    ancien = pd.DataFrame()
    if SORTIE_CSV.exists() and not a.reset:
        ancien = pd.read_csv(SORTIE_CSV, sep=";", encoding="utf-8-sig", dtype=str, keep_default_na=False)
        for col in ("comportement_ok", "citations_ok"):
            ancien[col] = ancien[col].astype(int)
        ancien["secondes"] = pd.to_numeric(ancien["secondes"])
    if a.rapport:
        print(rapport(ancien))
        return

    from rag_hybride import repondre
    from retrieval import _retriever
    p = _retriever().passages
    pages_de = dict(zip(p["passage_id"], zip(p["doc_id"], p["page"])))

    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    if a.questions:
        questions = [q for q in questions if q["id"] in a.questions]
    faits = set()
    if not ancien.empty:
        faits = set(zip(ancien[ancien.erreur == ""].id, ancien[ancien.erreur == ""].config))

    lignes = [] if ancien.empty else ancien.to_dict("records")
    a_faire = [(q, c) for q in questions for c in a.configs if (q["id"], c) not in faits]
    print(f"{len(a_faire)} cas à lancer ({len(faits)} déjà faits)\n")
    for i, (q, c) in enumerate(a_faire, 1):
        res = repondre(q["question"], c, corpus=q["corpus"])
        ligne = evaluer(q, res, pages_de)
        lignes = [l for l in lignes if not (l["id"] == q["id"] and l["config"] == c)] + [ligne]
        pd.DataFrame(lignes).to_csv(SORTIE_CSV, sep=";", index=False, encoding="utf-8-sig")
        etat = "ERREUR " + ligne["erreur"][:60] if ligne["erreur"] else \
            f"{ligne['obtenu']:<8} {'✓' if ligne['comportement_ok'] else '✗'}  rapports {ligne['rapports_trouves'] or '-':<4} " \
            f"requêtes {ligne['requetes_llm']}  {ligne['secondes']} s"
        print(f"[{i}/{len(a_faire)}] {q['id']:<3} {c:<17} {etat}")
        if ligne["erreur"] and ("RateLimit" in ligne["erreur"] or "429" in ligne["erreur"]):
            print("\nQuota Groq atteint : relancez la même commande plus tard (les cas réussis sont gardés).")
            break
        if i < len(a_faire):
            time.sleep(PAUSE_S)

    df = pd.DataFrame(lignes)
    print("\n" + rapport(df))
    print(f"\nenregistré : {SORTIE_CSV}\n             {SORTIE_MD}")
    print("Dernière étape : lire les réponses et remplir la colonne correct_manuel (1 / 0) du CSV.")


if __name__ == "__main__":
    main()
