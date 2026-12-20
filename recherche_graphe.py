"""Recherche dans le graphe de connaissances (personne B, semaine 3).

Principe, en 3 temps :
  1. REPÉRER les entités de la question : entreprises, années, indicateurs
     (on cherche le nom et les alias de chaque noeud dans la question).
  2. PARCOURIR le graphe à partir de ces entités, avec une profondeur limitée :
       profondeur 1 : entreprise -PUBLIE-> rapport   (gardé si son année est dans la question)
       profondeur 2 : rapport -DECLARE-> indicateur  (gardé si l'indicateur est dans la question)
  3. RÉCUPÉRER les passages associés aux relations sélectionnées.

Le résultat contient aussi les relations exploitées, pour les afficher dans l'interface.

Lancement : python recherche_graphe.py -q "What is the FY2018 capital expenditure for 3M?"
            python recherche_graphe.py --eval       (les 150 questions FinanceBench)
"""
import argparse
import re

import graphe as G

PROFONDEUR_MAX = 2
MAX_RAPPORTS = 6          # au-delà, la question est trop vague pour le graphe


def _motif(textes):
    alternatives = sorted({G.normaliser(t) for t in textes if G.normaliser(t)}, key=len, reverse=True)
    return re.compile(r"\b(?:" + "|".join(re.escape(a) for a in alternatives) + r")\b")


class RechercheGraphe:
    def __init__(self, chemin=None):
        if chemin is None:
            chemin = G.GRAPHE if G.GRAPHE.exists() else G.GRAPHE_ESSAI
        self.chemin = chemin
        self.g = G.charger(chemin)
        # un motif de recherche par entité (nom + alias)
        self.motifs = {}
        for n, d in self.g.nodes(data=True):
            if d["type"] in ("entreprise", "indicateur"):
                self.motifs[n] = (d["type"], _motif([d["nom"], *d.get("alias", [])]))

    # 1. Repérer les entités ---------------------------------------------------
    def entites(self, question):
        q = G.normaliser(question)
        trouve = {"entreprise": [], "indicateur": [], "annee": []}
        for n, (type_, motif) in self.motifs.items():
            if motif.search(q):
                trouve[type_].append(n)
        # années : "2018", "FY2018", "fiscal 2018", "FY 2018"
        for a in sorted(set(re.findall(r"(?<!\d)(20\d{2}|19\d{2})(?!\d)", question))):
            nid = G.id_noeud("annee", a)
            if nid in self.g:
                trouve["annee"].append(nid)
        return trouve

    # 2 et 3. Parcourir et récupérer --------------------------------------------
    def chercher(self, question, profondeur=PROFONDEUR_MAX):
        ent = self.entites(question)
        annees = {int(self.g.nodes[a]["nom"]) for a in ent["annee"]}
        relations, rapports = [], []
        raison = ""

        if not ent["entreprise"]:
            raison = "aucune entreprise du graphe dans la question"
        else:
            # profondeur 1 : rapports publiés par l'entreprise (filtrés par année).
            # Si aucun rapport pour ces années, on essaie l'année d'avant : une question
            # sur les prévisions 2023 se trouve souvent dans le rapport 2022.
            for essai in (annees, {a - 1 for a in annees}):
                for e in ent["entreprise"]:
                    for _, r, d in self.g.out_edges(e, data=True):
                        if d["type"] != "PUBLIE":
                            continue
                        if essai and self.g.nodes[r].get("annee") not in essai:
                            continue
                        rapports.append(r)
                        relations.append(self._relation(e, r, d))
                if rapports or not annees:
                    break
            if len(rapports) > MAX_RAPPORTS:
                raison = f"{len(rapports)} rapports possibles : précisez l'année"
                rapports, relations = [], []
            elif not rapports:
                raison = "aucun rapport de cette entreprise pour ces années"

        # profondeur 2 : indicateurs déclarés dans ces rapports
        if profondeur >= 2 and rapports:
            if not ent["indicateur"]:
                raison = "aucun indicateur reconnu : seuls les rapports sont identifiés"
            for r in rapports:
                for _, i, d in self.g.out_edges(r, data=True):
                    if d["type"] == "DECLARE" and i in ent["indicateur"]:
                        relations.append(self._relation(r, i, d))
            if ent["indicateur"] and not any(rel["type"] == "DECLARE" for rel in relations):
                raison = "indicateur reconnu, mais jamais cité dans ces rapports"

        # passages : ceux des relations de profondeur 2 (les plus précises) ;
        # à défaut, aucun (les rapports serviront à filtrer la recherche vectorielle)
        passages = []
        for rel in relations:
            if rel["type"] == "DECLARE":
                passages += [p for p in rel["passage_ids"] if p not in passages]
        return {
            "entites": {t: [self.g.nodes[n]["nom"] for n in ns] for t, ns in ent.items()},
            "rapports": [self.g.nodes[r]["nom"] for r in rapports],
            "relations": relations,
            "passage_ids": passages,
            "raison": raison,
        }

    def _relation(self, u, v, d):
        return {"source": self.g.nodes[u]["nom"], "type": d["type"], "cible": self.g.nodes[v]["nom"],
                "passage_ids": list(d["passage_ids"])}


def evaluer(rg):
    """Sur les 150 questions FinanceBench : entités reconnues, bon rapport, bonne page."""
    import pandas as pd
    from common import DATA, FB_PASSAGES
    q = pd.read_json(DATA / "financebench" / "annotations" / "financebench_open_source.jsonl", lines=True)
    pages = pd.read_parquet(FB_PASSAGES, columns=["passage_id", "page"]).set_index("passage_id").page
    lignes = []
    for r in q.itertuples(index=False):
        res = rg.chercher(r.question)
        pages_or = {e["evidence_page_num"] for e in r.evidence}
        trouvees = {int(pages[p]) for p in res["passage_ids"]}
        lignes.append({
            "type": r.question_type,
            "entreprise": bool(res["entites"]["entreprise"]),
            "indicateur": bool(res["entites"]["indicateur"]),
            "bon_rapport": r.doc_name in res["rapports"],
            "passages": len(res["passage_ids"]),
            "bonne_page": bool(pages_or & trouvees),
        })
    df = pd.DataFrame(lignes)
    pct = lambda s: f"{100 * s.mean():5.1f} %"
    print(f"{len(df)} questions FinanceBench")
    print(f"  entreprise reconnue        {pct(df.entreprise)}")
    print(f"  indicateur reconnu         {pct(df.indicateur)}")
    print(f"  bon rapport trouvé         {pct(df.bon_rapport)}")
    print(f"  bonne page parmi passages  {pct(df.bonne_page)}")
    avec = df[df.passages > 0]
    print(f"  questions avec passages    {pct(df.passages > 0)}  (médiane {avec.passages.median():.0f} passages)")
    print("\nPar type de question (bon rapport / bonne page) :")
    for t, s in df.groupby("type"):
        print(f"  {t:<20} {pct(s.bon_rapport)} / {pct(s.bonne_page)}")


def afficher(res):
    print("Entités :", {t: v for t, v in res["entites"].items() if v})
    print("Rapports :", res["rapports"])
    print("Relations exploitées :")
    for rel in res["relations"]:
        print(f"  {rel['source']} -{rel['type']}-> {rel['cible']}  ({len(rel['passage_ids'])} passage(s))")
    print(f"Passages : {len(res['passage_ids'])}  {res['passage_ids'][:8]}{' ...' if len(res['passage_ids']) > 8 else ''}")
    if res["raison"]:
        print("Remarque :", res["raison"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Recherche dans le graphe de connaissances")
    ap.add_argument("-q", "--question")
    ap.add_argument("--profondeur", type=int, default=PROFONDEUR_MAX)
    ap.add_argument("--eval", action="store_true", help="évaluer sur les 150 questions FinanceBench")
    a = ap.parse_args()
    rg = RechercheGraphe()
    print(f"Graphe : {rg.chemin.name} ({rg.g.number_of_nodes()} noeuds, {rg.g.number_of_edges()} relations)\n")
    if a.eval:
        evaluer(rg)
    else:
        afficher(rg.chercher(a.question or "What is the FY2018 capital expenditure amount for 3M?", a.profondeur))
