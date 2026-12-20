"""Format commun du graphe de connaissances (semaine 3).

Ce fichier est le « contrat » entre les deux parties du projet :
  - la personne A construit le vrai graphe et l'enregistre avec sauvegarder() ;
  - la personne B le relit avec charger() pour la recherche dans le graphe.

Le graphe est un networkx.MultiDiGraph (orienté, plusieurs relations possibles
entre deux mêmes noeuds), enregistré en JSON.

Noeud   : identifiant "type:nom_normalisé", par exemple "entreprise:3m"
          attributs : type, nom (nom affiché), alias (autres noms connus)
Relation: source -> cible
          attributs : type (PUBLIE, CONTIENT...), passage_ids (passages qui la
          justifient, OBLIGATOIRE), et d'autres au besoin (annee, valeur...)
"""
import json
import re
from collections import Counter
from pathlib import Path

import networkx as nx

from common import ROOT

GRAPH_DIR = ROOT / "graph"
GRAPHE_ESSAI = GRAPH_DIR / "graphe_essai.json"
GRAPHE = GRAPH_DIR / "graphe.json"          # le vrai graphe (construit par A)

TYPES_NOEUDS = {"entreprise", "secteur", "rapport", "section", "indicateur", "annee"}


def normaliser(nom):
    """Forme canonique d'un nom : minuscules, sans ponctuation, espaces uniques."""
    nom = str(nom).lower().replace("&", " and ")
    nom = re.sub(r"[^a-z0-9]+", " ", nom)
    return " ".join(nom.split())


def id_noeud(type_, nom):
    return f"{type_}:{normaliser(nom).replace(' ', '_')}"


def ajouter_noeud(g, type_, nom, alias=()):
    """Ajoute un noeud (ou complète ses alias s'il existe déjà) et rend son identifiant."""
    nid = id_noeud(type_, nom)
    if nid not in g:
        g.add_node(nid, type=type_, nom=str(nom), alias=[])
    connus = set(g.nodes[nid]["alias"])
    for a in alias:
        a = normaliser(a)
        if a and a != normaliser(nom) and a not in connus:
            g.nodes[nid]["alias"].append(a)
            connus.add(a)
    return nid


def ajouter_relation(g, source, cible, type_, passage_ids, **attributs):
    """Ajoute une relation ; si elle existe déjà (même type), fusionne ses passages."""
    for d in (g.get_edge_data(source, cible) or {}).values():
        if d["type"] == type_ and all(d.get(k) == v for k, v in attributs.items()):
            d["passage_ids"] = sorted(set(d["passage_ids"]) | set(passage_ids))
            return
    g.add_edge(source, cible, type=type_, passage_ids=sorted(set(passage_ids)), **attributs)


def sauvegarder(g, chemin=GRAPHE):
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    data = nx.node_link_data(g, edges="relations")
    chemin.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return chemin


def charger(chemin=GRAPHE):
    data = json.loads(Path(chemin).read_text(encoding="utf-8"))
    return nx.node_link_graph(data, edges="relations", multigraph=True, directed=True)


def verifier(g, passage_ids_connus=None):
    """Contrôles du format ; rend la liste des problèmes (vide si tout va bien)."""
    pbs = []
    for n, d in g.nodes(data=True):
        if d.get("type") not in TYPES_NOEUDS:
            pbs.append(f"noeud {n} : type inconnu {d.get('type')!r}")
        if "nom" not in d:
            pbs.append(f"noeud {n} : pas de nom")
    for u, v, d in g.edges(data=True):
        if not d.get("passage_ids"):
            pbs.append(f"relation {u} -{d.get('type')}-> {v} : aucun passage source")
        elif passage_ids_connus is not None:
            inconnus = [p for p in d["passage_ids"] if p not in passage_ids_connus]
            if inconnus:
                pbs.append(f"relation {u} -{d.get('type')}-> {v} : passages inconnus {inconnus[:3]}")
    return pbs


def resume(g):
    noeuds = Counter(d["type"] for _, d in g.nodes(data=True))
    relations = Counter(d["type"] for _, _, d in g.edges(data=True))
    lignes = [f"{g.number_of_nodes()} noeuds, {g.number_of_edges()} relations"]
    lignes += [f"  noeuds {t:<12} {n}" for t, n in noeuds.most_common()]
    lignes += [f"  relations {t:<12} {n}" for t, n in relations.most_common()]
    return "\n".join(lignes)
