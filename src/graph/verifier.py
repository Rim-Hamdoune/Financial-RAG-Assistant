"""Verification manuelle : echantillon de relations a relire, puis calcul du taux d'erreur.
  python -m src.graph.verifier echantillon --n 30      -> results/graph_verification.csv (colonne 'correct' a remplir : 1 ou 0)
  python -m src.graph.verifier taux                    -> taux d'erreur a copier dans l'etat d'avancement"""
import argparse
import csv
import random
import pandas as pd
from .build_graph import load_passages
from .kg import KnowledgeGraph


def echantillon(kg_path, passages_dir, n=30, seed=42, out="results/graph_verification.csv"):
    kg = KnowledgeGraph.load(kg_path)
    texts = dict(zip(*[load_passages(passages_dir)[c] for c in ("passage_id", "text")]))
    rels = list(kg.relations())
    rnd = random.Random(seed)
    # relations a verifier en priorite : les valeurs extraites (DECLARE avec valeur)
    decl = [r for r in rels if r["type"] == "DECLARE" and "valeur" in r["attributs"]]
    autres = [r for r in rels if not (r["type"] == "DECLARE" and "valeur" in r["attributs"])]
    pick = rnd.sample(decl, min(len(decl), n * 2 // 3)) + rnd.sample(autres, min(len(autres), n - n * 2 // 3))
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["source", "type", "cible", "attributs", "passage_id", "extrait", "correct", "commentaire"])
        for r in pick:
            pid = r["passage_ids"][0]
            t, val = texts.get(pid, ""), str(r["attributs"].get("valeur", ""))
            i = max(t.find(val), 0) if val else 0
            w.writerow([kg.G.nodes[r["source"]]["nom"], r["type"], kg.G.nodes[r["cible"]]["nom"], r["attributs"],
                        pid, t[max(0, i - 150):i + 150].replace("\n", " "), "", ""])
    print(f"{len(pick)} relations ecrites dans {out}")


def taux(path="results/graph_verification.csv"):
    df = None
    with open(path, "rb") as f:
        debut = f.read(4)
    if debut.startswith(b"PK"):                       # en realite un fichier Excel (.xlsx)
        df = pd.read_excel(path)
    else:
        for enc in ("utf-8-sig", "utf-16", "cp1252"):  # UTF-8, Unicode Excel, Windows
            try:
                df = pd.read_csv(path, sep=None, engine="python", encoding=enc)
                break
            except (UnicodeError, pd.errors.ParserError):
                continue
    if df is None or "correct" not in df.columns:
        raise SystemExit(f"Impossible de lire {path} : remplacez-le par le CSV fourni, sans l'ouvrir dans Excel.")
    df["correct"] = pd.to_numeric(df["correct"], errors="coerce")
    df = df[df["correct"].isin([0, 1])]
    err = 1 - df["correct"].mean()
    print(f"{len(df)} relations verifiees, taux d'erreur = {err:.0%}")
    print(df.groupby("type")["correct"].agg(["count", "mean"]).rename(columns={"mean": "taux_correct"}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["echantillon", "taux"])
    ap.add_argument("--kg", default="data/graph/kg.json")
    ap.add_argument("--passages", default="data/processed")
    ap.add_argument("--n", type=int, default=30)
    a = ap.parse_args()
    echantillon(a.kg, a.passages, a.n) if a.cmd == "echantillon" else taux()
