"""Étape 3 : calculer les embeddings, construire l'index FAISS, le sauvegarder
puis vérifier qu'il se recharge sans recalcul.

Lancement (les deux corpus, par défaut) : python 03_build_index.py
Lancement (un seul fichier)             : python 03_build_index.py --passages processed/finqa_passages.parquet

Les vecteurs sont calculés par blocs et mis en cache dans index/cache/ :
- si le calcul est interrompu (veille, fermeture du terminal), le relancer reprend
  au dernier bloc terminé au lieu de tout recommencer ;
- un corpus déjà calculé n'est pas recalculé (ex. FinQA quand on ajoute FinanceBench).
Le cache dépend du modèle et du contenu des passages : si l'un change, il est recalculé.

Sortie dans index/ :
    index.faiss       vecteurs (ligne i = passage i)
    passages.parquet  texte, identifiants et métadonnées, dans le même ordre
    embeddings.npy    vecteurs bruts
    config.json       modèle, dimension, préfixes, date
"""
import argparse
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from common import (DEFAULT_MODEL, INDEX_DIR, PASSAGE_FILES, passage_prefix,
                    query_prefix, validate_passages)

BLOCK = 2048  # passages par bloc sauvegardé (~1 min de calcul sur CPU)

ap = argparse.ArgumentParser()
ap.add_argument("--passages", nargs="+",
                default=[str(p) for p in PASSAGE_FILES if p.exists()])
ap.add_argument("--model", default=DEFAULT_MODEL)
ap.add_argument("--out", default=str(INDEX_DIR))
ap.add_argument("--batch-size", type=int, default=32)
args = ap.parse_args()

out = Path(args.out)
cache = out / "cache"
cache.mkdir(parents=True, exist_ok=True)
model = SentenceTransformer(args.model)


def fingerprint(df: pd.DataFrame) -> str:
    h = hashlib.sha1(args.model.encode())
    for pid, text in zip(df["passage_id"], df["text"]):
        h.update(pid.encode())
        h.update(text.encode())
    return h.hexdigest()[:12]


def embed_file(path: str, df: pd.DataFrame) -> np.ndarray:
    """Calcule (ou relit depuis le cache) les vecteurs d'un fichier de passages, bloc par bloc."""
    key = f"{Path(path).stem}_{fingerprint(df)}"
    texts = [passage_prefix(args.model) + t for t in df["text"]]
    n_blocks = (len(texts) + BLOCK - 1) // BLOCK
    blocks, t0, done_now, from_cache = [], time.time(), 0, 0
    for b in range(n_blocks):
        f = cache / f"{key}_{b:04d}.npy"
        if f.exists():
            blocks.append(np.load(f))
            from_cache += 1
            continue
        part = texts[b * BLOCK:(b + 1) * BLOCK]
        emb = model.encode(part, batch_size=args.batch_size, normalize_embeddings=True,
                           convert_to_numpy=True, show_progress_bar=False).astype("float32")
        np.save(f, emb)
        blocks.append(emb)
        done_now += len(part)
        rate = (time.time() - t0) / done_now
        left = sum(len(texts[i * BLOCK:(i + 1) * BLOCK]) for i in range(b + 1, n_blocks))
        print(f"  {Path(path).name} : bloc {b + 1}/{n_blocks} "
              f"(reste environ {left * rate / 60:.0f} min)", flush=True)
    if from_cache:
        print(f"  {Path(path).name} : {from_cache}/{n_blocks} bloc(s) relu(s) depuis le cache")
    return np.vstack(blocks)


frames, vectors = [], []
for path in args.passages:
    df = pd.read_parquet(path)
    validate_passages(df)
    print(f"{path} : {len(df)} passages")
    vectors.append(embed_file(path, df))
    frames.append(df)

df = pd.concat(frames, ignore_index=True)
validate_passages(df)  # vérifie aussi l'unicité des identifiants entre les deux corpus
# Les deux corpus n'ont pas le même type de « position » (texte pour FinQA, numéro pour FinanceBench) :
# on la convertit en texte pour pouvoir enregistrer un seul fichier.
df["position"] = df["position"].astype(str)
emb = np.vstack(vectors)
print(f"Total : {len(df)} passages {df['corpus'].value_counts().to_dict()}, vecteurs {emb.shape}")

# Vecteurs normalisés + produit scalaire = similarité cosinus.
# IndexFlatIP : recherche exacte, suffisante jusqu'à quelques centaines de milliers de passages.
index = faiss.IndexFlatIP(emb.shape[1])
index.add(emb)

faiss.write_index(index, str(out / "index.faiss"))
df.to_parquet(out / "passages.parquet", index=False)
np.save(out / "embeddings.npy", emb)
config = {
    "model": args.model, "dim": int(emb.shape[1]), "n_passages": len(df),
    "corpus": df["corpus"].value_counts().to_dict(),
    "query_prefix": query_prefix(args.model), "passage_prefix": passage_prefix(args.model),
    "metric": "cosine (inner product sur vecteurs normalisés)",
    "sources": args.passages, "created": datetime.now().isoformat(timespec="seconds"),
}
(out / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False))

# --- Vérification du rechargement, sans recalcul ---
idx2 = faiss.read_index(str(out / "index.faiss"))
df2 = pd.read_parquet(out / "passages.parquet")
assert idx2.ntotal == len(df2) == len(df), "index et passages désalignés"
check = np.linspace(0, len(df) - 1, 5).astype(int)   # 5 passages répartis dans tout l'index
_, I = idx2.search(emb[check], 1)
# un passage doit se retrouver lui-même (ou un passage au texte strictement identique)
assert all(i == c or np.array_equal(emb[i], emb[c]) for i, c in zip(I[:, 0], check)), \
    "un passage ne se retrouve pas lui-même"
print(f"Index sauvegardé dans {out}/ et rechargé : {idx2.ntotal} vecteurs, alignement vérifié.")
