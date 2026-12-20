"""Construit le graphe a partir des passages (parquet) SANS appel LLM.
Usage : python -m src.graph.build_graph [--passages data/processed] [--out data/graph/kg.json] [--limit-docs N]
Sorties : data/graph/kg.json (format interne) et graph/graphe.json (format commun lu par la recherche de B).

Entreprise, annee et type de chaque rapport : lus dans les metadonnees FinanceBench
(financebench_document_information.jsonl) ; repli sur parse_doc_id() si le rapport n'y est pas.
Le nom d'un noeud Rapport est le doc_id des passages (ex. 3M_2018_10K) : la recherche hybride
filtre les passages par doc_id."""
import argparse
import glob
import json
import os
from collections import Counter
from pathlib import Path
import pandas as pd
from . import schema
from .extraction import extract_declarations
from .kg import KnowledgeGraph


ROOT = Path(__file__).resolve().parents[2]
META_PATH = ROOT / "data" / "financebench" / "annotations" / "financebench_document_information.jsonl"
TYPES_DOC = {"10k": "10-K", "10k_annualreport": "10-K", "10q": "10-Q", "8k": "8-K", "earnings": "Earnings"}


def load_meta(path=META_PATH):
    if not Path(path).exists():
        return {}
    m = pd.read_json(path, lines=True)
    return {r.doc_name: {"company": schema.canon_company(r.company), "year": int(r.doc_period),
                         "type": TYPES_DOC.get(str(r.doc_type).lower(), str(r.doc_type))}
            for r in m.itertuples(index=False)}


def doc_info(doc_id, meta):
    """{company, year, type, nom} ; nom = doc_id. None si le rapport n'est pas reconnu."""
    info = meta.get(doc_id) or schema.parse_doc_id(doc_id)
    if not info:
        return None
    return {**info, "nom": str(doc_id)}


def build_graph(df: pd.DataFrame, kg=None, limit_docs=None, meta=None):
    kg = kg or KnowledgeGraph()
    meta = load_meta() if meta is None else meta
    cnt = Counter()
    for n_doc, (doc_id, g) in enumerate(df.groupby("doc_id", sort=True)):
        if limit_docs and n_doc >= limit_docs:
            break
        info = doc_info(doc_id, meta)
        if not info:
            cnt["docs_non_reconnus"] += 1
            continue
        cnt["docs"] += 1
        ent = kg.add_node("Entreprise", info["company"], alias=schema.COMPANY_ALIASES.get(info["company"], []))
        rap = kg.add_node("Rapport", info["nom"], alias=[f"{info['company']} {info['year']} {info['type']}"])
        pids = g["passage_id"].tolist()
        kg.add_relation(ent, "PUBLIE", rap, {"annee": info["year"], "type": info["type"]}, pids[:3])
        if "section" in g.columns:
            gs = g[g["section"].fillna("") != ""]
            for sec, gg in gs.groupby("section"):
                s = kg.add_node("Section", f"{info['nom']} - {sec}", alias=[str(sec)])
                kg.add_relation(rap, "CONTIENT", s, {}, gg["passage_id"].tolist())
        for row in g.itertuples():
            # indicateur cite dans le passage, meme sans valeur lue (les passages n'ont pas de retours
            # a la ligne : la lecture des tableaux par ligne s'applique rarement)
            for canon in dict.fromkeys(m[0] for m in schema.find_metrics(row.text)):
                ind = kg.add_node("Indicateur", canon, alias=schema.METRIC_ALIASES[canon])
                kg.add_relation(rap, "DECLARE", ind, {}, [row.passage_id])
                cnt["mentions"] += 1
            # valeurs lues (indicateur, valeur, annee)
            for d in extract_declarations(row.text, doc_year=info["year"]):
                ind = kg.add_node("Indicateur", d["metric"], alias=schema.METRIC_ALIASES[d["metric"]])
                kg.add_relation(rap, "DECLARE", ind, {"valeur": d["valeur"], "annee": d["annee"]}, [row.passage_id])
                if d["annee"]:
                    an = kg.add_node("Annee", str(d["annee"]), alias=[f"FY{d['annee']}"])
                    kg.add_relation(ind, "CONCERNE", an, {}, [row.passage_id])
                cnt["declarations"] += 1
    return kg, cnt


def load_passages(folder):
    files = sorted(glob.glob(os.path.join(folder, "*passages*.parquet")))
    if not files:
        raise SystemExit(f"Aucun *passages*.parquet dans {folder}")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return df.drop_duplicates("passage_id")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--passages", default="data/processed")
    ap.add_argument("--out", default="data/graph/kg.json")
    ap.add_argument("--limit-docs", type=int, default=None)
    a = ap.parse_args()
    kg, cnt = build_graph(load_passages(a.passages), limit_docs=a.limit_docs)
    kg.save(a.out)
    st = {**kg.stats(), **dict(cnt)}
    os.makedirs("results", exist_ok=True)
    json.dump(st, open("results/graph_stats.json", "w"), indent=2, ensure_ascii=False)
    print(json.dumps(st, indent=2, ensure_ascii=False))
    from .export_graphe import exporter_et_sauvegarder
    exporter_et_sauvegarder(kg)
