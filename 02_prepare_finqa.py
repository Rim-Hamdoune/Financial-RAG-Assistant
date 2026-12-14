"""Étape 2 : convertir le corpus FinQA au format commun des passages.

FinQA est déjà découpé : un passage = une entrée de corpus.parquet.
Seuls les passages trop longs pour le modèle (> MAX_WORDS) sont redécoupés
en fenêtres qui se chevauchent, pour ne rien perdre à la troncature.

Lancement : python 02_prepare_finqa.py
Sortie    : processed/finqa_passages.parquet
"""
import re

import pandas as pd

from common import (CORPUS_ID, CORPUS_TEXT, FINQA_DIR, PASSAGE_COLUMNS,
                    PROCESSED, pick, validate_passages)

MAX_WORDS = 300   # ~ 400-450 tokens, sous la limite de 512 des modèles bge/e5
OVERLAP = 50


# Le nettoyage (clean) et le découpage en fenêtres (windows) sont définis dans chunkers.py,
# qui contient aussi les autres stratégies de découpage comparées par 06_compare.py.
from chunkers import clean, windows  # noqa: E402


corpus = pd.read_parquet(FINQA_DIR / "corpus.parquet")
cid, ctext = pick(corpus, CORPUS_ID, "id"), pick(corpus, CORPUS_TEXT, "texte")
has_title = "title" in corpus.columns

rows = []
for r in corpus.to_dict("records"):
    orig_id = str(r[cid])
    text = clean(str(r[ctext] or "").strip())
    title = str(r.get("title") or "").strip() if has_title else ""
    if title and title not in text:
        text = f"{title}\n{text}"
    if not text:
        continue

    page = re.search(r"page[_\s-]?(\d+)", orig_id, re.I)
    base_pos = f"page {page.group(1)}, " if page else ""

    words = text.split()
    chunks = [text] if len(words) <= MAX_WORDS else [" ".join(w) for w in windows(words, MAX_WORDS, OVERLAP)]
    for k, chunk in enumerate(chunks):
        multi = len(chunks) > 1
        rows.append({
            "passage_id": f"finqa::{orig_id}" + (f"::c{k}" if multi else ""),
            "text": chunk,
            "doc_id": orig_id,
            "position": base_pos + (f"fenêtre {k + 1}/{len(chunks)}" if multi else "passage entier"),
            "source": "FinQA – finqa_retrieval/corpus.parquet",
            "corpus": "finqa",
            "orig_id": orig_id,   # sert à relier les résultats aux qrels
        })

out = pd.DataFrame(rows)[PASSAGE_COLUMNS + ["orig_id"]]
validate_passages(out)
PROCESSED.mkdir(exist_ok=True)
out.to_parquet(PROCESSED / "finqa_passages.parquet", index=False)

n_fixed = sum(clean(str(t)) != str(t) for t in corpus[ctext])
print(f"Caractères Unicode corrigés dans {n_fixed} passages sur {len(corpus)}")
print(f"{len(corpus)} entrées -> {len(out)} passages "
      f"({(out['position'].str.contains('fenêtre')).sum()} issus d'un redécoupage)")
print(out.head(3).to_string(max_colwidth=80))