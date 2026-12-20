import os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pandas as pd
from src.graph import schema
from src.graph.extraction import extract_declarations
from src.graph.build_graph import build_graph
from src.graph.kg import KnowledgeGraph
from src.generation import variante

assert schema.canon_company("3M Company") == schema.canon_company("MMM") == "3M"
assert schema.normalize_metric("Capex") == "capital expenditure"
assert schema.parse_doc_id("AMERICANEXPRESS_2022_10K")["company"] == "American Express"
assert schema.parse_doc_id("ADI/2009/page_49.pdf")["year"] == 2009

t1 = "Year ended December 31 | 2018 | 2017\nNet sales | 32,765 | 31,657\nCapital expenditures were $1,577 million in 2018, compared to 2017."
t2 = "December 31 2018 2017\nTotal assets\n36,500\n34,100\n"
d = extract_declarations(t1, 2018)
print(d)
assert {(x["metric"], x["valeur"], x["annee"]) for x in d} >= {("revenue", "32,765", 2018), ("revenue", "31,657", 2017), ("capital expenditure", "1,577", 2018)}
d2 = extract_declarations(t2, 2018)
assert {(x["metric"], x["valeur"], x["annee"]) for x in d2} == {("total assets", "36,500", 2018), ("total assets", "34,100", 2017)}

df = pd.DataFrame([
    {"passage_id": "FB_000001", "doc_id": "3M_2018_10K", "text": t1, "section": "Item 7. MD&A", "corpus": "financebench"},
    {"passage_id": "FB_000002", "doc_id": "3M_2018_10K", "text": t2, "section": "", "corpus": "financebench"},
    {"passage_id": "FB_000003", "doc_id": "ADOBE_2017_10K", "text": "Revenue | 7,302 | 5,854\nYear 2017 2016", "section": "", "corpus": "financebench"},
])
kg, cnt = build_graph(df)
p = tempfile.mktemp(suffix=".json"); kg.save(p); kg2 = KnowledgeGraph.load(p)
print(kg2.stats())
assert kg2.stats() == kg.stats()
ents = kg2.entites_dans("What was MMM's capex in FY2018?")
print(ents)
assert "entreprise::3m" in ents and "indicateur::capital-expenditure" in ents and "annee::2018" in ents
r = kg2.passages_lies(ents, 2, annee=2018, entreprises=["entreprise::3m"])
print(r)
assert "FB_000001" in r["passage_ids"] and all("ADOBE" not in x["source"].upper() for x in r["relations"])

ps = [{"passage_id": "FB_000001", "doc_id": "3M_2018_10K", "text": t1}]
assert variante.juger_heuristique("3M revenue in 2019?", ps)["suffisant"] is False
assert variante.juger_heuristique("Adobe revenue in 2018?", ps)["suffisant"] is False
assert variante.juger_heuristique("3M revenue in 2018?", ps) is None
assert variante.juger("3M revenue in 2019?", ps)["source"] == "heuristique"
assert variante._parse('ok {"suffisant": "true", "raison": "x"}')["suffisant"] is True
print(variante.reformuler("What was 3M's revenue in FY2018?", "wrong year", use_llm=False))
print("OK (partie A)")

# format commun (graphe.py de B) : le rapport s'appelle comme le doc_id des passages
from src.graph.export_graphe import exporter
import graphe as G
g = exporter(kg2)
assert not G.verifier(g), G.verifier(g)
assert G.id_noeud("rapport", "3M_2018_10K") in g and g.nodes[G.id_noeud("rapport", "3M_2018_10K")]["annee"] == 2018
assert schema.canon_company("JPMorgan Chase") == "JPMorgan"
print("format commun OK")
