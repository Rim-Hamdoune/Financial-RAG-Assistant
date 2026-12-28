"""Afficher un cas à annoter (semaine 4) : question, réponse attendue, réponse du système et
texte complet des 5 passages transmis, pour remplir evaluation/annotations_X.csv.

Lancement :
    python voir_cas.py B01                 # les 3 configurations de la question B01
    python voir_cas.py B01 --config hybride
Les passages justificatifs déclarés dans le fichier de questions sont marqués [JUSTIFICATIF].
Si deux configurations ont transmis exactement les mêmes passages, c'est indiqué : la même ligne
de pertinence peut alors être recopiée.
"""
import argparse
import json
import textwrap

import pandas as pd

from common import FB_PASSAGES, FINQA_PASSAGES, RESULTS, ROOT

CONFIGS = ["vectoriel", "hybride", "hybride_variante"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("id")
    ap.add_argument("--config", choices=CONFIGS)
    a = ap.parse_args()
    aut = a.id[0]
    q = {x["id"]: x for x in json.loads((ROOT / "evaluation" / f"questions_{aut}.json").read_text(encoding="utf-8"))}[a.id]
    res = pd.read_csv(RESULTS / "evaluation" / f"resultats_{aut}.csv", sep=";", encoding="utf-8-sig",
                      dtype=str, keep_default_na=False)
    res = res[res.id == a.id]
    textes = pd.concat([pd.read_parquet(FB_PASSAGES, columns=["passage_id", "text", "doc_id", "page"]),
                        pd.read_parquet(FINQA_PASSAGES, columns=["passage_id", "text", "doc_id"])]).set_index("passage_id")
    just = set(q.get("passages_justificatifs", []))
    print("=" * 100)
    print(f"{a.id} [{q['categorie']}] {q['question']}")
    print(f"Attendu : {q['elements_attendus']}   |   justificatifs : {', '.join(just) or 'aucun'}")
    vus = {}
    for c in ([a.config] if a.config else CONFIGS):
        r = res[res.config == c]
        if r.empty:
            continue
        r = r.iloc[0]
        ps = json.loads(r.passages)
        cle = tuple(p["passage_id"] for p in ps)
        print("\n" + "-" * 100)
        print(f"[{c}] obtenu : {r.obtenu}   |   réponse : {r.reponse}")
        if cle in vus:
            print(f"   -> mêmes passages que [{vus[cle]}] : recopier la même pertinence.")
            continue
        vus[cle] = c
        for p in ps:
            t = textes.loc[p["passage_id"]]
            lieu = f"{t.doc_id}" + (f", page {int(t.page)}" if "page" in t and pd.notna(t.page) else "")
            marque = "  [JUSTIFICATIF]" if p["passage_id"] in just else ""
            print(f"\n  {p['rang']}. {p['passage_id']} ({p['origine']}) – {lieu}{marque}")
            print(textwrap.indent(textwrap.fill(str(t.text), 96), "     "))
    print()


if __name__ == "__main__":
    main()