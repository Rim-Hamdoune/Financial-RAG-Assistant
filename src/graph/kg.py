"""Graphe de connaissances en memoire (NetworkX) + sauvegarde/chargement JSON (format convenu avec B).

Fichier : {"noeuds":[{id,type,nom,alias}], "relations":[{source,type,cible,attributs,passage_ids}]}"""
import json
import os
from collections import Counter
import networkx as nx
from . import schema

MAX_IDS = 200  # plafond de passage_ids par relation (taille du fichier)


class KnowledgeGraph:
    def __init__(self):
        self.G = nx.MultiDiGraph()
        self._index = {}
        self._patterns = None

    # ---- construction -------------------------------------------------
    def add_node(self, type_, nom, alias=None):
        nid = schema.make_id(type_, nom)
        al = set(alias or []) | {nom}
        if nid in self.G:
            self.G.nodes[nid]["alias"] = sorted(set(self.G.nodes[nid]["alias"]) | al)
        else:
            self.G.add_node(nid, type=type_, nom=nom, alias=sorted(al))
        self._patterns = None
        return nid

    def add_relation(self, source, type_, cible, attributs=None, passage_ids=()):
        attributs = dict(attributs or {})
        k = (source, type_, cible, json.dumps(attributs, sort_keys=True, ensure_ascii=False))
        ids = list(dict.fromkeys(passage_ids))
        if k in self._index:  # meme relation : on fusionne les passages sources
            d = self.G[source][cible][self._index[k]]
            d["passage_ids"] = list(dict.fromkeys(d["passage_ids"] + ids))[:MAX_IDS]
        else:
            self._index[k] = self.G.add_edge(source, cible, type=type_, attributs=attributs, passage_ids=ids[:MAX_IDS])

    # ---- sauvegarde ---------------------------------------------------
    def relations(self):
        for u, v, d in self.G.edges(data=True):
            yield {"source": u, "type": d["type"], "cible": v, "attributs": d["attributs"], "passage_ids": d["passage_ids"]}

    def save(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        data = {"noeuds": [{"id": n, **{k: d[k] for k in ("type", "nom", "alias")}} for n, d in self.G.nodes(data=True)],
                "relations": list(self.relations())}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        kg = cls()
        for n in data["noeuds"]:
            kg.G.add_node(n["id"], type=n["type"], nom=n["nom"], alias=n["alias"])
        for r in data["relations"]:
            kg.add_relation(r["source"], r["type"], r["cible"], r["attributs"], r["passage_ids"])
        return kg

    # ---- lecture / aide pour B ---------------------------------------
    def stats(self):
        nt = Counter(d["type"] for _, d in self.G.nodes(data=True))
        rt = Counter(d["type"] for _, _, d in self.G.edges(data=True))
        return {"n_noeuds": self.G.number_of_nodes(), "n_relations": self.G.number_of_edges(),
                "noeuds": dict(nt), "relations": dict(rt),
                "entreprises": nt.get("Entreprise", 0), "rapports": nt.get("Rapport", 0)}

    def entites_dans(self, texte, types=("Entreprise", "Indicateur", "Annee")):
        """Ids des noeuds dont un alias apparait dans le texte (ordre d'apparition)."""
        if self._patterns is None:
            self._patterns = [(n, [schema._word_re(a) for a in d["alias"]])
                              for n, d in self.G.nodes(data=True) if d["type"] in types]
        hits = []
        for n, rxs in self._patterns:
            pos = [m.start() for rx in rxs for m in [rx.search(texte)] if m]
            if pos:
                hits.append((min(pos), n))
        return [n for _, n in sorted(hits)]

    def _rapport_entreprises(self, rid):
        return {u for u, _, d in self.G.in_edges(rid, data=True) if d["type"] == "PUBLIE"}

    def passages_lies(self, seeds, profondeur=1, annee=None, entreprises=None, max_relations=50):
        """Parcours de `profondeur` niveaux (1 ou 2) depuis les noeuds `seeds`.
        On ne traverse pas les noeuds hub (Indicateur, Annee) sauf s'ils sont des seeds.
        annee : ne garde que les DECLARE de cette annee ; entreprises : ne garde que les rapports de ces entreprises.
        -> {"relations": [...lisibles...], "passage_ids": [...]}"""
        seeds = set(seeds)
        frontier, seen, edges = set(seeds), set(seeds), {}
        for _ in range(profondeur):
            nxt = set()
            for n in frontier:
                if n not in seeds and self.G.nodes[n]["type"] in ("Indicateur", "Annee"):
                    continue
                for u, v, k, d in list(self.G.out_edges(n, keys=True, data=True)) + list(self.G.in_edges(n, keys=True, data=True)):
                    edges[(u, v, k)] = d
                    nxt |= {u, v} - seen
            seen |= nxt
            frontier = nxt
        rels = []
        for (u, v, _), d in edges.items():
            if annee is not None and d["type"] == "DECLARE" and d["attributs"].get("annee") != annee:
                continue
            if entreprises and d["type"] in ("DECLARE", "CONTIENT") and not (self._rapport_entreprises(u) & set(entreprises)):
                continue
            score = (u in seeds) + (v in seeds)
            rels.append((score, {"source": self.G.nodes[u]["nom"], "type": d["type"], "cible": self.G.nodes[v]["nom"],
                                 "attributs": d["attributs"], "passage_ids": d["passage_ids"]}))
        rels = [r for _, r in sorted(rels, key=lambda x: -x[0])][:max_relations]
        pids = list(dict.fromkeys(p for r in rels for p in r["passage_ids"]))
        return {"relations": rels, "passage_ids": pids}
