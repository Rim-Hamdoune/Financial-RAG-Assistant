"""Évaluation de la semaine 4 : jeu de questions annoté, trois configurations, mesures et tableaux.

Conventions : voir repartition_RAG_semaine4.pdf (format des questions, grille 0/1/2, mesures).

Commandes
---------
  # 1. vérifier un fichier de questions (format, identifiants des passages, pages) : 0 requête
  python evaluation_semaine4.py --verifier evaluation/questions_A.json

  # 2. lancer les questions sur les 3 configurations (environ 5 à 6 requêtes Groq par question)
  python evaluation_semaine4.py --questions evaluation/questions_A.json
  #    -> results/evaluation/resultats_A.csv   une ligne par (question, configuration)
  #    -> evaluation/annotations_A.csv         modèle d'annotation à compléter (notes déjà saisies conservées)
  #    options : --configs hybride ... ; --ids A01 A02 ; --reset ; --pause 6

  # 3. calculer les mesures et les tableaux avec tous les fichiers disponibles : 0 requête
  python evaluation_semaine4.py --metriques
  #    -> results/evaluation/metriques.csv et results/evaluation/tableau_comparatif.md

Les exécutions reprennent là où elles se sont arrêtées (quota Groq atteint, coupure) : il suffit de
relancer la même commande. Pour tester sans quota : $env:LLM_PROVIDER="mock".

Fichier d'annotation (séparateur « ; », UTF-8, à ne pas enregistrer en .xlsx) : colonnes à remplir
  pertinence  5 notes 0/1/2 séparées par des virgules, dans l'ordre des passages (ex. 2,0,1,0,0)
  fidelite, exactitude, sources   0/1/2 (vides si le système s'est abstenu, voir la grille)
  justification                    texte court
Pour une abstention, exactitude est pré-remplie (2 si la question est sans réponse, 0 sinon).
"""
import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import pandas as pd

from common import FB_PASSAGES, FINQA_PASSAGES, RESULTS, ROOT

CONFIGS = ["vectoriel", "hybride", "hybride_variante"]
CATEGORIES = ["factuelle", "multi", "sans_reponse"]
K = 5
DOSSIER_EVAL = ROOT / "evaluation"
DOSSIER_RES = RESULTS / "evaluation"
COLONNES_NOTES = ["pertinence", "fidelite", "exactitude", "sources", "justification"]
SEP = ";"


# ------------------------------------------------------------------ fichiers
def auteure_de(chemin, questions):
    """A, B... d'après le nom du fichier (questions_A.json) ou le champ auteure."""
    m = re.match(r"questions_(\w+)$", Path(chemin).stem)
    if m:
        return m.group(1)
    return (questions[0].get("auteure") if questions else None) or Path(chemin).stem


def charger_questions(chemin):
    qs = json.loads(Path(chemin).read_text(encoding="utf-8"))
    for q in qs:                                   # compatibilité avec questions_test.json (semaine 3)
        q.setdefault("elements_attendus", q.get("reponse_attendue", ""))
        q.setdefault("passages_justificatifs", [])
        q.setdefault("documents", [])
        q.setdefault("pages", {})
        q.setdefault("corpus", None)
        if q.get("categorie") not in CATEGORIES:
            q["categorie"] = "sans_reponse" if q.get("attendu") == "abstain" else \
                ("multi" if len(q["documents"]) > 1 else "factuelle")
        q.setdefault("attendu", "abstain" if q["categorie"] == "sans_reponse" else "answer")
    return qs


def lire_csv(chemin):
    if not Path(chemin).exists():
        return pd.DataFrame()
    return pd.read_csv(chemin, sep=SEP, encoding="utf-8-sig", dtype=str, keep_default_na=False)


def ecrire_csv(df, chemin):
    Path(chemin).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(chemin, sep=SEP, index=False, encoding="utf-8-sig")


# ------------------------------------------------------------------ 1. vérification du format
def verifier(chemin):
    qs = json.loads(Path(chemin).read_text(encoding="utf-8"))
    fb = pd.read_parquet(FB_PASSAGES, columns=["passage_id", "doc_id", "page"])
    fq = pd.read_parquet(FINQA_PASSAGES, columns=["passage_id", "doc_id"])
    info = {r.passage_id: (r.doc_id, r.page) for r in fb.itertuples(index=False)}
    info.update({r.passage_id: (r.doc_id, None) for r in fq.itertuples(index=False)})
    docs = set(fb.doc_id) | set(fq.doc_id)
    pbs, ids = [], set()
    obligatoires = ["id", "categorie", "question", "attendu", "elements_attendus",
                    "passages_justificatifs", "documents", "pages"]
    for i, q in enumerate(qs):
        nom = q.get("id", f"#{i}")
        for champ in obligatoires:
            if champ not in q:
                pbs.append(f"{nom} : champ manquant « {champ} »")
        if nom in ids:
            pbs.append(f"{nom} : identifiant en double")
        ids.add(nom)
        if q.get("categorie") not in CATEGORIES:
            pbs.append(f"{nom} : catégorie {q.get('categorie')!r} (attendu : {', '.join(CATEGORIES)})")
        attendu = "abstain" if q.get("categorie") == "sans_reponse" else "answer"
        if q.get("attendu") != attendu:
            pbs.append(f"{nom} : attendu doit valoir « {attendu} » pour la catégorie {q.get('categorie')}")
        if q.get("usage", "evaluation") != "evaluation":
            pbs.append(f"{nom} : usage doit valoir « evaluation »")
        if q.get("categorie") == "sans_reponse":
            if q.get("passages_justificatifs"):
                pbs.append(f"{nom} : une question sans réponse ne doit pas avoir de passages justificatifs")
            continue
        if not q.get("passages_justificatifs"):
            pbs.append(f"{nom} : aucun passage justificatif")
        for d in q.get("documents", []):
            if d not in docs:
                pbs.append(f"{nom} : document inconnu {d!r}")
        pages = {(d, int(p)) for d, ps in (q.get("pages") or {}).items() for p in ps}
        for pid in q.get("passages_justificatifs", []):
            if pid not in info:
                pbs.append(f"{nom} : passage inconnu {pid!r}")
                continue
            doc, page = info[pid]
            if q.get("documents") and doc not in q["documents"]:
                pbs.append(f"{nom} : {pid} vient de {doc}, absent de « documents »")
            if page is not None and pages and (doc, int(page)) not in pages:
                pbs.append(f"{nom} : {pid} est en page {page} de {doc} (pages déclarées : "
                           f"{sorted(p for d, p in pages if d == doc)} ; numérotation à partir de 0)")
    compte = pd.Series([q.get("categorie") for q in qs]).value_counts().to_dict()
    print(f"{len(qs)} questions : " + ", ".join(f"{c} {compte.get(c, 0)}" for c in CATEGORIES))
    print("Aucun problème." if not pbs else f"{len(pbs)} problème(s) :")
    for p in pbs:
        print("  -", p)
    return not pbs


# ------------------------------------------------------------------ 2. exécution
def requetes_llm(res):
    """Nombre (approximatif) de requêtes Groq utilisées par un cas."""
    n = 0 if str((res["meta"] or {}).get("model", "")).startswith("aucun") else 1
    for d in res["decisions"] or []:
        if d["action"] == "jugement" and d.get("source") == "llm":
            n += 1
        if d["action"].startswith("correction 1"):
            n += 1
    return n


def ligne_resultat(q, aut, res):
    passages = [{"rang": i + 1, "passage_id": p["passage_id"], "doc_id": p.get("doc_id"),
                 "origine": p.get("origine", ""), "score": round(float(p.get("score") or 0), 4)}
                for i, p in enumerate(res["passages"])]
    just = set(q["passages_justificatifs"])
    return {
        "id": q["id"], "auteure": aut, "categorie": q["categorie"], "config": res["config"],
        "question": q["question"], "attendu": q["attendu"],
        "obtenu": "erreur" if res["erreur"] else ("abstain" if res["abstained"] else "answer"),
        "reponse": res["answer"].strip(), "elements_attendus": q["elements_attendus"],
        "passages": json.dumps(passages, ensure_ascii=False),
        "preuve_presente": "" if not just else int(any(p["passage_id"] in just for p in passages)),
        "citations": " ".join(res.get("cited_ids") or []),
        "citations_valides": int(bool(res["check"]) and (bool(res["check"].get("ok"))
                                                         or (res["abstained"] and not res["check"].get("invented")))),
        "citations_inventees": " ".join((res["check"] or {}).get("invented", [])),
        "corrections": (res["recherche"] or {}).get("corrections", 0) if res["config"] == "hybride_variante" else 0,
        "requetes_llm": requetes_llm(res) if not res["erreur"] else "",
        "secondes": res["secondes"].get("total"),
        "erreur": res["erreur"] or "",
    }


def maj_annotations(chemin, resultats, questions):
    """Crée ou complète le fichier d'annotation, sans effacer les notes déjà saisies."""
    ancien = lire_csv(chemin)
    notes = {}
    if not ancien.empty:
        for r in ancien.to_dict("records"):
            notes[(r["id"], r["config"])] = r
    cat = {q["id"]: q["categorie"] for q in questions}
    lignes = []
    for r in resultats.to_dict("records"):
        if r["erreur"]:
            continue
        ps = json.loads(r["passages"])
        texte_passages = " | ".join(f"{p['rang']}:{p['passage_id']} ({p['origine']})" for p in ps)
        base = {"id": r["id"], "config": r["config"], "categorie": r["categorie"], "question": r["question"],
                "obtenu": r["obtenu"], "reponse": r["reponse"], "elements_attendus": r["elements_attendus"],
                "passages": texte_passages}
        avant = notes.get((r["id"], r["config"]), {})
        for col in COLONNES_NOTES:
            base[col] = avant.get(col, "")
        if avant and avant.get("passages") and avant["passages"] != texte_passages and avant.get("pertinence"):
            base["justification"] = ("[passages modifiés depuis l'annotation : revoir la pertinence] "
                                     + base["justification"]).strip()
        if r["obtenu"] == "abstain" and not base["exactitude"]:
            base["exactitude"] = "2" if cat.get(r["id"]) == "sans_reponse" else "0"
        if cat.get(r["id"]) == "sans_reponse" and not base["pertinence"]:
            base["pertinence"] = "-"                      # pas de mesure de récupération
        lignes.append(base)
    df = pd.DataFrame(lignes)
    ordre = {c: i for i, c in enumerate(CONFIGS)}
    df = df.sort_values(["id", "config"], key=lambda s: s.map(ordre) if s.name == "config" else s)
    ecrire_csv(df, chemin)
    return df


def executer(chemin, configs, ids, reset, pause):
    from rag_hybride import repondre
    questions = charger_questions(chemin)
    if ids:
        questions = [q for q in questions if q["id"] in ids]
    aut = auteure_de(chemin, questions)
    sortie = DOSSIER_RES / f"resultats_{aut}.csv"
    ancien = pd.DataFrame() if reset else lire_csv(sortie)
    faits = set()
    if not ancien.empty:
        ok = ancien[ancien.erreur == ""]
        faits = set(zip(ok.id, ok.config))
    lignes = [] if ancien.empty else ancien.to_dict("records")
    a_faire = [(q, c) for q in questions for c in configs if (q["id"], c) not in faits]
    print(f"Fichier {chemin} (auteure {aut}) : {len(a_faire)} cas à lancer, {len(faits)} déjà faits\n")
    for i, (q, c) in enumerate(a_faire, 1):
        res = repondre(q["question"], c, corpus=q["corpus"])
        ligne = {k: ("" if v is None else str(v)) for k, v in ligne_resultat(q, aut, res).items()}
        lignes = [l for l in lignes if not (l["id"] == q["id"] and l["config"] == c)] + [ligne]
        ecrire_csv(pd.DataFrame(lignes), sortie)
        etat = ("ERREUR " + ligne["erreur"][:70]) if ligne["erreur"] else \
            f"{ligne['obtenu']:<8} preuve {ligne['preuve_presente'] or '-'}  requêtes {ligne['requetes_llm']}  {ligne['secondes']} s"
        print(f"[{i}/{len(a_faire)}] {q['id']:<4} {c:<17} {etat}")
        if ligne["erreur"] and ("RateLimit" in ligne["erreur"] or "429" in ligne["erreur"]):
            print("\nQuota Groq atteint : relancez la même commande plus tard (les cas réussis sont gardés).")
            break
        if i < len(a_faire):
            time.sleep(pause)
    toutes = charger_questions(chemin)
    df = lire_csv(sortie)
    annot = maj_annotations(DOSSIER_EVAL / f"annotations_{aut}.csv", df, toutes)
    print(f"\nrésultats   : {sortie}")
    print(f"annotations : {DOSSIER_EVAL / f'annotations_{aut}.csv'} ({len(annot)} lignes à compléter)")


# ------------------------------------------------------------------ 3. mesures
def notes_pertinence(texte, n):
    if not texte or texte.strip() in ("-", ""):
        return None
    vals = [v.strip() for v in re.split(r"[,\s]+", texte.strip()) if v.strip()]
    try:
        vals = [int(v) for v in vals]
    except ValueError:
        return None
    return (vals + [None] * n)[:n] if len(vals) >= 1 else None


def dcg(gains):
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def mesures():
    questions = {}
    for f in sorted(DOSSIER_EVAL.glob("questions_*.json")):
        for q in charger_questions(f):
            questions[q["id"]] = q
    res = pd.concat([lire_csv(f) for f in sorted(DOSSIER_RES.glob("resultats_*.csv"))] or [pd.DataFrame()],
                    ignore_index=True)
    ann = pd.concat([lire_csv(f) for f in sorted(DOSSIER_EVAL.glob("annotations_*.csv"))] or [pd.DataFrame()],
                    ignore_index=True)
    if res.empty:
        sys.exit("Aucun fichier results/evaluation/resultats_*.csv : lancez d'abord --questions.")
    res = res[res.erreur == ""]
    notes = {} if ann.empty else {(r["id"], r["config"]): r for r in ann.to_dict("records")}

    # 1) notes de pertinence par passage, toutes configurations confondues (pour Recall et l'idéal de nDCG)
    grade = {}
    for r in res.to_dict("records"):
        ps = json.loads(r["passages"])
        g = notes_pertinence(notes.get((r["id"], r["config"]), {}).get("pertinence", ""), len(ps))
        for p, v in zip(ps, g or []):
            if v is not None:
                grade[(r["id"], p["passage_id"])] = max(v, grade.get((r["id"], p["passage_id"]), 0))
    for qid, q in questions.items():
        for pid in q["passages_justificatifs"]:
            grade[(qid, pid)] = 2                       # justificatif vérifié = pertinent

    lignes = []
    for r in res.to_dict("records"):
        q = questions.get(r["id"])
        if q is None:
            continue
        ps = json.loads(r["passages"])[:K]
        n = notes.get((r["id"], r["config"]), {})
        rep = q["categorie"] != "sans_reponse"
        ligne = {"id": r["id"], "auteure": r["auteure"], "categorie": q["categorie"], "config": r["config"],
                 "obtenu": r["obtenu"], "abstention_correcte": "", "refus_injustifie": "",
                 "P@5": "", "Recall@5": "", "MRR": "", "nDCG@5": "",
                 # recalculée avec le fichier de questions actuel (passages justificatifs corrigés après coup)
                 "preuve_presente": "" if not q["passages_justificatifs"] else
                 int(any(p["passage_id"] in set(q["passages_justificatifs"]) for p in ps)),
                 "passages_juges": "", "fidelite": num(n.get("fidelite")), "exactitude": num(n.get("exactitude")),
                 "sources": num(n.get("sources")), "citations_valides": int(r["citations_valides"] or 0),
                 "corrections": int(float(r["corrections"] or 0)), "requetes_llm": num(r["requetes_llm"]),
                 "secondes": num(r["secondes"])}
        if not rep:
            ligne["abstention_correcte"] = int(r["obtenu"] == "abstain")
        else:
            ligne["refus_injustifie"] = int(r["obtenu"] == "abstain")
            gains = [grade.get((r["id"], p["passage_id"])) for p in ps]
            juges = sum(g is not None for g in gains)
            gains = [g or 0 for g in gains]
            pert = [g == 2 for g in gains]
            connus = {pid for (qid, pid), g in grade.items() if qid == r["id"] and g == 2}
            ideal = sorted([g for (qid, _), g in grade.items() if qid == r["id"]], reverse=True)[:K]
            ligne.update({
                "P@5": sum(pert) / K,
                "Recall@5": (sum(pert) / len(connus)) if connus else math.nan,
                "MRR": next((1 / (i + 1) for i, x in enumerate(pert) if x), 0.0),
                "nDCG@5": (dcg(gains) / dcg(ideal)) if ideal and dcg(ideal) > 0 else math.nan,
                "passages_juges": f"{juges}/{len(ps)}",
            })
        lignes.append(ligne)
    m = pd.DataFrame(lignes)
    DOSSIER_RES.mkdir(parents=True, exist_ok=True)
    m.to_csv(DOSSIER_RES / "metriques.csv", sep=SEP, index=False, encoding="utf-8-sig")
    texte = rapport(m, res, questions)
    (DOSSIER_RES / "tableau_comparatif.md").write_text(texte, encoding="utf-8")
    print(texte[:texte.find("## Détail par question")] if "## Détail par question" in texte else texte)
    print(f"enregistré : {DOSSIER_RES / 'metriques.csv'}\n             {DOSSIER_RES / 'tableau_comparatif.md'}")


def _moy(s, pct=False):
    s = pd.to_numeric(s, errors="coerce").dropna()
    if s.empty:
        return "–"
    return f"{100 * s.mean():.0f} %" if pct else f"{s.mean():.2f}"


def _somme(s):
    s = pd.to_numeric(s, errors="coerce").dropna()
    return f"{int(s.sum())}/{len(s)}" if len(s) else "–"


def tableau(m, titre):
    lignes = [titre, "",
              "| Configuration | P@5 | Recall@5 | MRR | nDCG@5 | Preuve présente | Exactitude (0-2) | Fidélité (0-2) | "
              "Sources (0-2) | Abstention correcte | Refus injustifié | Corrections | Requêtes Groq | Temps moyen |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in CONFIGS:
        s = m[m.config == c]
        if s.empty:
            continue
        lignes.append(f"| {c} | {_moy(s['P@5'])} | {_moy(s['Recall@5'])} | {_moy(s['MRR'])} | {_moy(s['nDCG@5'])} | "
                      f"{_somme(s['preuve_presente'])} | {_moy(s['exactitude'])} | {_moy(s['fidelite'])} | "
                      f"{_moy(s['sources'])} | {_somme(s['abstention_correcte'])} | {_somme(s['refus_injustifie'])} | "
                      f"{int(s['corrections'].sum())} | {int(pd.to_numeric(s['requetes_llm']).sum())} | "
                      f"{s['secondes'].mean():.1f} s |")
    return lignes + [""]


def rapport(m, res, questions):
    n_q = m.id.nunique()
    juges = m[m.passages_juges != ""].passages_juges.str.split("/", expand=True).astype(int) \
        if (m.passages_juges != "").any() else None
    couverture = f"{juges[0].sum()}/{juges[1].sum()} passages transmis jugés ({100 * juges[0].sum() / juges[1].sum():.0f} %)" \
        if juges is not None and juges[1].sum() else "aucun"
    annotes = m.exactitude.notna().sum()
    L = ["# Évaluation de la semaine 4 : tableau comparatif des trois configurations", "",
         f"{n_q} questions ({', '.join(f'{c} : {m[m.config == m.config.iloc[0]].categorie.eq(c).sum()}' for c in CATEGORIES)}) "
         f"× {m.config.nunique()} configurations ; même corpus, même index, même LLM, k = {K}.", "",
         f"Couverture des jugements de pertinence : {couverture}. Cas notés en exactitude : {annotes}/{len(m)}. "
         "Un passage est pertinent s'il est noté 2 ou s'il est un passage justificatif ; Recall@5 et nDCG@5 ne "
         "voient que les passages pertinents connus (jugés ou justificatifs). Les questions sans réponse sont "
         "exclues des mesures de récupération.", ""]
    L += tableau(m, "## Par configuration (toutes les questions)")
    for c in CATEGORIES:
        if (m.categorie == c).any():
            L += tableau(m[m.categorie == c], f"## Catégorie « {c} »")

    def comparer(a, b, titre):
        out = [titre, "", f"| Question | Catégorie | {a} | {b} | Changement |", "|---|---|---|---|---|"]
        for qid, s in m.groupby("id", sort=True):
            ra, rb = s[s.config == a], s[s.config == b]
            if ra.empty or rb.empty:
                continue
            ra, rb = ra.iloc[0], rb.iloc[0]
            def resume(r):
                ex = "" if math.isnan(r.exactitude) else f", exactitude {int(r.exactitude)}"
                pr = f", preuve {r.preuve_presente}" if r.preuve_presente != "" else ""
                return f"{r.obtenu}{pr}{ex}"
            ea, eb = ra.exactitude, rb.exactitude
            chg = "–" if (math.isnan(ea) or math.isnan(eb)) else ("mieux" if eb > ea else "moins bien" if eb < ea else "=")
            out.append(f"| {qid} | {ra.categorie} | {resume(ra)} | {resume(rb)} | {chg} |")
        return out + [""]
    L += comparer("vectoriel", "hybride", "## Apport du graphe (vectoriel → hybride)")
    L += comparer("hybride", "hybride_variante", "## Apport de la variante (hybride → hybride + variante)")
    L += ["## Détail par question", "", "| Question | Configuration | Obtenu | P@5 | Recall@5 | nDCG@5 | Exactitude | "
          "Fidélité | Sources | Requêtes | Temps |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda x: "–" if x == "" or (isinstance(x, float) and math.isnan(x)) else (f"{x:.2f}" if isinstance(x, float) else str(x))
    for r in m.sort_values(["id", "config"]).to_dict("records"):
        L.append(f"| {r['id']} | {r['config']} | {r['obtenu']} | {f(r['P@5'])} | {f(r['Recall@5'])} | "
                 f"{f(r['nDCG@5'])} | {f(r['exactitude'])} | {f(r['fidelite'])} | {f(r['sources'])} | "
                 f"{f(r['requetes_llm'])} | {f(r['secondes'])} s |")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------ programme principal
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Évaluation de la semaine 4")
    ap.add_argument("--verifier", metavar="FICHIER", help="vérifier un fichier de questions (0 requête)")
    ap.add_argument("--questions", metavar="FICHIER", help="lancer ces questions sur les configurations")
    ap.add_argument("--metriques", action="store_true", help="calculer mesures et tableaux (0 requête)")
    ap.add_argument("--configs", nargs="*", choices=CONFIGS, default=CONFIGS)
    ap.add_argument("--ids", nargs="*", help="seulement ces identifiants")
    ap.add_argument("--reset", action="store_true", help="ignorer les résultats déjà obtenus")
    ap.add_argument("--pause", type=float, default=6, help="secondes entre deux cas (10 requêtes/minute)")
    a = ap.parse_args()
    if a.verifier:
        sys.exit(0 if verifier(a.verifier) else 1)
    elif a.questions:
        executer(a.questions, a.configs, a.ids, a.reset, a.pause)
    elif a.metriques:
        mesures()
    else:
        ap.print_help()