"""Étape 3 : calculer les embeddings, construire l'index FAISS, le sauvegarder
puis vérifier qu'il se recharge sans recalcul.

Lancement (FinQA seul)            : python 03_build_index.py
Lancement (avec FinanceBench de A) :
    python 03_build_index.py --passages processed/finqa_passages.parquet processed/financebench_passages.parquet

Sortie dans index/ :
    index.faiss       vecteurs (ligne i = passage i)
    passages.parquet  texte, identifiants et métadonnées, dans le même ordre
    embeddings.npy    vecteurs bruts (réindexation sans recalcul)
    config.json       modèle, dimension, préfixes, date
"""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from common import (DEFAULT_MODEL, INDEX_DIR, PROCESSED, passage_prefix,
                    query_prefix, validate_passages)

ap = argparse.ArgumentParser()
ap.add_argument("--passages", nargs="+", default=[str(PROCESSED / "finqa_passages.parquet")])
ap.add_argument("--model", default=DEFAULT_MODEL)
ap.add_argument("--out", default=str(INDEX_DIR))
ap.add_argument("--batch-size", type=int, default=32)
args = ap.parse_args()

df = pd.concat([pd.read_parquet(p) for p in args.passages], ignore_index=True)
validate_passages(df)
print(f"{len(df)} passages chargés ({df['corpus'].value_counts().to_dict()})")

model = SentenceTransformer(args.model)
t0 = time.time()
emb = model.encode([passage_prefix(args.model) + t for t in df["text"]],
                   batch_size=args.batch_size, normalize_embeddings=True,
                   show_progress_bar=True, convert_to_numpy=True).astype("float32")
print(f"Embeddings : {emb.shape} en {time.time() - t0:.0f} s")

# Vecteurs normalisés + produit scalaire = similarité cosinus.
# IndexFlatIP : recherche exacte, suffisante jusqu'à quelques centaines de milliers de passages.
index = faiss.IndexFlatIP(emb.shape[1])
index.add(emb)

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
faiss.write_index(index, str(out / "index.faiss"))
df.to_parquet(out / "passages.parquet", index=False)
np.save(out / "embeddings.npy", emb)
config = {
    "model": args.model, "dim": int(emb.shape[1]), "n_passages": len(df),
    "query_prefix": query_prefix(args.model), "passage_prefix": passage_prefix(args.model),
    "metric": "cosine (inner product sur vecteurs normalisés)",
    "sources": args.passages, "created": datetime.now().isoformat(timespec="seconds"),
}
(out / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False))

# --- Vérification du rechargement, sans recalcul ---
idx2 = faiss.read_index(str(out / "index.faiss"))
df2 = pd.read_parquet(out / "passages.parquet")
assert idx2.ntotal == len(df2) == len(df), "index et passages désalignés"
_, I = idx2.search(emb[:5], 1)
assert (I[:, 0] == np.arange(5)).all(), "un passage ne se retrouve pas lui-même"
print(f"Index sauvegardé dans {out}/ et rechargé : {idx2.ntotal} vecteurs, alignement vérifié.")
