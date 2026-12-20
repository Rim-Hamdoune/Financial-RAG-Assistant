"""Graphe d'ESSAI (personne B, semaine 3), construit sans LLM.

But : avoir tout de suite un graphe au format commun (graphe.py) pour coder et
tester la recherche dans le graphe, pendant que la personne A construit le vrai.
Il couvre les 84 rapports FinanceBench et utilise seulement :
  - les métadonnées des rapports (entreprise, secteur, type, année) ;
  - les sections déjà repérées dans les passages ;
  - une petite liste d'indicateurs financiers et de leurs synonymes.

Entités  : entreprise, secteur, rapport, annee, section, indicateur
Relations: entreprise -APPARTIENT_A-> secteur
           entreprise -PUBLIE-> rapport
           rapport    -CONCERNE-> annee
           rapport    -CONTIENT-> section
           rapport    -DECLARE-> indicateur   (passages qui citent l'indicateur)
Chaque relation garde les passage_id qui la justifient.

Lancement : python graphe_essai.py
Sortie    : graph/graphe_essai.json
"""
import re
from collections import defaultdict

import pandas as pd

from common import DATA, FB_PASSAGES
import graphe as G

META = DATA / "financebench" / "annotations" / "financebench_document_information.jsonl"

# Autres noms sous lesquels une entreprise peut apparaître dans une question
ALIAS_ENTREPRISES = {
    "3M": ["3M Company", "MMM"],
    "Activision Blizzard": ["Activision"],
    "AES Corporation": ["AES"],
    "Amazon": ["Amazon.com"],
    "AMD": ["Advanced Micro Devices"],
    "American Express": ["AmEx"],
    "American Water Works": ["American Water"],
    "Block": ["Square"],
    "Coca-Cola": ["The Coca-Cola Company", "Coca Cola", "Coke"],
    "CVS Health": ["CVS"],
    "JPMorgan": ["JPMorgan Chase", "JP Morgan", "JPM"],
    "Johnson & Johnson": ["J&J", "JNJ", "Johnson and Johnson"],
    "Kraft Heinz": ["Kraft"],
    "Lockheed Martin": ["Lockheed"],
    "McDonalds": ["McDonald's", "McDonald"],
    "MGM Resorts": ["MGM"],
    "PG&E Corporation": ["PG&E", "Pacific Gas and Electric"],
    "Ulta Beauty": ["Ulta"],
}

# Indicateurs financiers : nom harmonisé -> synonymes cherchés dans les passages
INDICATEURS = {
    "revenue": ["revenue", "revenues", "net sales", "total sales"],
    "net income": ["net income", "net earnings", "net loss"],
    "capital expenditure": ["capital expenditure", "capital expenditures", "capex",
                            "purchases of property plant and equipment",
                            "payments for property plant and equipment"],
    "operating income": ["operating income", "income from operations", "operating profit"],
    "gross margin": ["gross margin", "gross profit"],
    "operating cash flow": ["net cash provided by operating activities", "cash from operations",
                            "operating cash flow", "cash flow from operations", "operating cashflow"],
    "free cash flow": ["free cash flow", "free cashflow"],
    "total assets": ["total assets"],
    "long-term debt": ["long term debt", "total debt"],
    "dividends": ["dividends paid", "cash dividends", "dividend per share"],
    "earnings per share": ["earnings per share", "diluted eps", "basic eps"],
    "cost of goods sold": ["cost of goods sold", "cost of sales", "cost of revenue"],
    "inventory": ["inventory", "inventories"],
    "accounts receivable": ["accounts receivable"],
    "research and development": ["research and development"],
    "depreciation and amortization": ["depreciation and amortization", "depreciation"],
    "share repurchases": ["repurchases of common stock", "share repurchase", "stock repurchase"],
    "shareholders equity": ["shareholders equity", "stockholders equity", "total equity"],
}

TYPES_DOC = {"10k": "10-K", "10k_annualreport": "10-K", "10q": "10-Q", "8k": "8-K", "earnings": "Earnings"}


def section_harmonisee(section, type_doc):
    """'ITEM 8. FINANCIAL STATEMENTS...' et 'Item 8. Financial Statements...' -> '10-K Item 8'."""
    if not isinstance(section, str) or not section.strip():
        return None
    m = re.search(r"\bitem\s*(\d+[a-z]?(?:\.\d+)?)", section, flags=re.I)
    if m:
        return f"{type_doc} Item {m.group(1).upper()}"
    return None


def motifs_indicateurs():
    motifs = {}
    for nom, synonymes in INDICATEURS.items():
        alternatives = "|".join(re.escape(G.normaliser(s)) for s in synonymes)
        motifs[nom] = re.compile(rf"\b(?:{alternatives})\b")
    return motifs


def construire():
    meta = pd.read_json(META, lines=True)
    passages = pd.read_parquet(FB_PASSAGES)
    meta = meta[meta.doc_name.isin(set(passages.doc_id))]      # les 84 rapports du corpus
    g = __import__("networkx").MultiDiGraph()

    par_doc = {doc: grp for doc, grp in passages.groupby("doc_id")}
    motifs = motifs_indicateurs()

    for r in meta.itertuples(index=False):
        grp = par_doc[r.doc_name]
        type_doc = TYPES_DOC.get(str(r.doc_type).lower(), str(r.doc_type))
        couverture = grp[grp.page == grp.page.min()].passage_id.tolist()   # 1re page

        ent = G.ajouter_noeud(g, "entreprise", r.company, ALIAS_ENTREPRISES.get(r.company, []))
        sec = G.ajouter_noeud(g, "secteur", r.gics_sector)
        rap = G.ajouter_noeud(g, "rapport", r.doc_name)
        g.nodes[rap].update(annee=int(r.doc_period), type_doc=type_doc, entreprise=r.company)
        an = G.ajouter_noeud(g, "annee", str(r.doc_period), [f"FY{r.doc_period}", f"fiscal {r.doc_period}"])

        G.ajouter_relation(g, ent, sec, "APPARTIENT_A", couverture, origine="metadonnees")
        G.ajouter_relation(g, ent, rap, "PUBLIE", couverture, origine="metadonnees")
        G.ajouter_relation(g, rap, an, "CONCERNE", couverture, origine="metadonnees")

        sections = defaultdict(list)
        indicateurs = defaultdict(list)
        for p in grp.itertuples(index=False):
            s = section_harmonisee(p.section, type_doc)
            if s:
                sections[s].append(p.passage_id)
            texte = G.normaliser(p.text)
            for nom, motif in motifs.items():
                if motif.search(texte):
                    indicateurs[nom].append(p.passage_id)

        for s, ids in sections.items():
            G.ajouter_relation(g, rap, G.ajouter_noeud(g, "section", s), "CONTIENT", ids, origine="sections")
        for nom, ids in indicateurs.items():
            ind = G.ajouter_noeud(g, "indicateur", nom, INDICATEURS[nom])
            G.ajouter_relation(g, rap, ind, "DECLARE", ids, origine="mots-cles")

    return g, set(passages.passage_id)


if __name__ == "__main__":
    g, connus = construire()
    pbs = G.verifier(g, connus)
    print(G.resume(g))
    print(f"\nproblèmes de format : {len(pbs)}")
    for p in pbs[:10]:
        print("  ", p)
    chemin = G.sauvegarder(g, G.GRAPHE_ESSAI)
    relu = G.charger(chemin)
    assert relu.number_of_nodes() == g.number_of_nodes() and relu.number_of_edges() == g.number_of_edges()
    print(f"\nenregistré et relu : {chemin}")

    # Exemple : ce que le graphe sait du rapport 3M 2018
    rap = G.id_noeud("rapport", "3M_2018_10K")
    print(f"\nExemple : relations de {rap}")
    for _, v, d in relu.out_edges(rap, data=True):
        if d["type"] != "CONTIENT":
            print(f"  -{d['type']}-> {relu.nodes[v]['nom']:<28} {len(d['passage_ids'])} passage(s)")
