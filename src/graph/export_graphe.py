"""Conversion du graphe de la personne A (KnowledgeGraph, data/graph/kg.json) vers le format
commun (graphe.py) lu par la recherche de la personne B : graph/graphe.json.

Lancé automatiquement à la fin de python -m src.graph.build_graph.
Seul : python -m src.graph.export_graphe        (relit data/graph/kg.json)
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import graphe as G                      # graphe.py, à la racine du dépôt
from .kg import KnowledgeGraph

TYPES = {"Entreprise": "entreprise", "Rapport": "rapport", "Section": "section",
         "Indicateur": "indicateur", "Annee": "annee"}


def exporter(kg):
    g = __import__("networkx").MultiDiGraph()
    ids = {}
    # Rapport : le nom DOIT être le doc_id des passages (ex. "3M_2018_10K")
    publie = {v: (u, d) for u, v, d in kg.G.edges(data=True) if d["type"] == "PUBLIE"}
    for n, d in kg.G.nodes(data=True):
        t = TYPES[d["type"]]
        if t == "rapport":
            doc_id = d["nom"]                       # nom du rapport = doc_id des passages
            nid = G.ajouter_noeud(g, t, doc_id, [a for a in d["alias"] if a != doc_id])
            u, rel = publie.get(n, (None, {}))
            g.nodes[nid].update(annee=rel.get("attributs", {}).get("annee"),
                                type_doc=rel.get("attributs", {}).get("type"),
                                entreprise=kg.G.nodes[u]["nom"] if u else None)
        else:
            nid = G.ajouter_noeud(g, t, d["nom"], [a for a in d["alias"] if a != d["nom"]])
        ids[n] = nid
    for u, v, d in kg.G.edges(data=True):
        attrs = {("type_doc" if k == "type" else k): v2 for k, v2 in (d.get("attributs") or {}).items()}
        G.ajouter_relation(g, ids[u], ids[v], d["type"], d["passage_ids"], **attrs)
    return g


def exporter_et_sauvegarder(kg, chemin=None):
    """Convertit, vérifie (passages existants) et enregistre dans graph/graphe.json."""
    import pandas as pd
    from common import FB_PASSAGES
    g = exporter(kg)
    connus = set(pd.read_parquet(FB_PASSAGES, columns=["passage_id"]).passage_id) if FB_PASSAGES.exists() else None
    pbs = G.verifier(g, connus)
    print("\nFormat commun :", G.resume(g), sep="\n")
    print(f"problèmes de format : {len(pbs)}", *pbs[:5], sep="\n  ")
    print("enregistré :", G.sauvegarder(g, chemin or G.GRAPHE))
    return g


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kg", default="data/graph/kg.json")
    a = ap.parse_args()
    exporter_et_sauvegarder(KnowledgeGraph.load(a.kg))
