"""Test réel du juge de la variante corrective (personne A), SANS l'index FAISS.

Pour 4 questions FinanceBench, on fabrique 3 jeux de passages dont on connaît la bonne réponse :
  bonne_page      : les passages de la page de preuve           -> attendu : suffisant      (1 appel LLM)
  mauvaise_annee  : un rapport de la même entreprise, autre année -> attendu : insuffisant  (contrôle gratuit)
  mauvaise_page   : le bon rapport, mais d'autres pages           -> attendu : insuffisant   (1 appel LLM)
puis une reformulation par le LLM (1 appel).

Coût : environ 9 requêtes Groq. Lancement (depuis la racine du dépôt) :
    python tests/test_juge.py
Sortie : results/test_juge.csv + tableau à l'écran (à copier dans l'état d'avancement).
"""
import random
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.generation.variante import juger, reformuler  # noqa: E402

N_QUESTIONS = 4
ANN = ROOT / "data" / "financebench" / "annotations"


def charger():
    q = pd.read_json(ANN / "financebench_open_source.jsonl", lines=True)
    meta = pd.read_json(ANN / "financebench_document_information.jsonl", lines=True).drop_duplicates("doc_name")
    p = pd.read_parquet(ROOT / "data" / "processed" / "financebench_passages.parquet")
    return q, meta, p


def jeux(r, meta, p, rnd):
    doc = p[p.doc_id == r.doc_name]
    pages = {e["evidence_page_num"] for e in r.evidence}
    bonne = doc[doc.page.isin(pages)].head(3)
    autre_page = doc[~doc.page.isin(pages)]
    mauvaise_page = autre_page.sample(min(3, len(autre_page)), random_state=rnd.randint(0, 10**6))
    entreprise = meta.set_index("doc_name").loc[r.doc_name, "company"]
    autres_docs = [d for d in meta[meta.company == entreprise].doc_name if d != r.doc_name and d in set(p.doc_id)]
    annee = str(meta.set_index("doc_name").loc[r.doc_name, "doc_period"])
    autres_docs = [d for d in autres_docs if annee not in d]
    mauvaise_annee = p[p.doc_id == autres_docs[0]].head(3) if autres_docs else None
    return {"bonne_page": (bonne, True), "mauvaise_annee": (mauvaise_annee, False),
            "mauvaise_page": (mauvaise_page, False)}


def main():
    q, meta, p = charger()
    rnd = random.Random(42)
    # questions d'indicateurs dont l'entreprise a au moins un autre rapport dans le corpus
    docs_par_ent = meta[meta.doc_name.isin(set(p.doc_id))].groupby("company").doc_name.nunique()
    q = q[q.question_type == "metrics-generated"].copy()
    q["entreprise"] = q.doc_name.map(meta.set_index("doc_name").company)
    q = q[q.entreprise.map(docs_par_ent) > 1].sort_values("financebench_id").head(N_QUESTIONS)

    lignes = []
    for r in q.itertuples(index=False):
        for cas, (df, attendu) in jeux(r, meta, p, rnd).items():
            if df is None or df.empty:
                continue
            passages = df[["passage_id", "doc_id", "page", "text"]].to_dict("records")
            t = time.perf_counter()
            v = juger(r.question, passages)
            lignes.append({"question": r.question[:90], "rapport": r.doc_name, "cas": cas,
                           "attendu": "suffisant" if attendu else "insuffisant",
                           "verdict": "suffisant" if v["suffisant"] else "insuffisant",
                           "correct": int(v["suffisant"] == attendu), "source": v.get("source"),
                           "raison": v.get("raison"), "secondes": round(time.perf_counter() - t, 1)})
            print(f"{cas:<15} attendu {lignes[-1]['attendu']:<12} -> {lignes[-1]['verdict']:<12} "
                  f"({lignes[-1]['source']}) {lignes[-1]['raison'][:70]}")

    df = pd.DataFrame(lignes)
    out = ROOT / "results" / "test_juge.csv"
    out.parent.mkdir(exist_ok=True)
    df.to_csv(out, index=False, sep=";", encoding="utf-8-sig")
    print(f"\n{len(df)} jugements, {df.correct.sum()} corrects ({100 * df.correct.mean():.0f} %)")
    print(df.groupby("cas").agg(n=("correct", "size"), corrects=("correct", "sum")).to_string())
    print(df.source.value_counts().rename("source des verdicts").to_string())
    lisibles = df[df.source == "llm"].raison.ne("the reviewer answer could not be parsed").mean()
    print(f"réponses du LLM lisibles (JSON) : {100 * lisibles:.0f} %")

    r0 = q.iloc[0]
    print("\nReformulation (1 appel LLM) :")
    print("  question :", r0.question)
    print("  requête  :", reformuler(r0.question, "the passages do not contain the value for this fiscal year"))
    print(f"\nenregistré : {out}")


if __name__ == "__main__":
    main()
