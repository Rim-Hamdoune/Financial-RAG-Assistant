"""Étape 2 : convertir le corpus FinQA au format commun des passages.

Découpage utilisé : basé sur la STRUCTURE du texte (chunk_structure, dans chunkers.py).
  - on ne coupe jamais au milieu d'une phrase ;
  - chaque tableau forme un passage à lui seul, avec sa légende ;
  - les passages font au plus 300 mots ; un extrait plus court reste entier.
Choix justifié par 06_compare.py : c'est le meilleur des découpages testés sur FinQA
(recall@5 de 70,9 % contre 63,8 % pour les fenêtres de 300 mots utilisées au départ,
avec 40 % de texte en moins envoyé au LLM).
FinanceBench garde son propre découpage (fenêtres de 250 mots, page par page) : le format commun
des passages permet à chaque corpus d'avoir le découpage qui lui convient.

Lancement : python 02_prepare_finqa.py
Sortie    : processed/finqa_passages.parquet
Ensuite   : python 03_build_index.py   (seuls les vecteurs FinQA sont recalculés, ~7 min)
"""
import re

import pandas as pd

from chunkers import chunk_structure, clean
from common import (CORPUS_ID, CORPUS_TEXT, FINQA_DIR, PASSAGE_COLUMNS,
                    PROCESSED, pick, validate_passages)

MAX_WORDS = 300   # ~ 400-450 tokens, sous la limite de 512 des modèles bge/e5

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

    chunks = chunk_structure(text, MAX_WORDS)
    for k, chunk in enumerate(chunks):
        multi = len(chunks) > 1
        contenu = "tableau" if "[[" in chunk else "texte"
        rows.append({
            "passage_id": f"finqa::{orig_id}" + (f"::c{k}" if multi else ""),
            "text": chunk,
            "doc_id": orig_id,
            "position": base_pos + (f"partie {k + 1}/{len(chunks)} ({contenu})" if multi else "passage entier"),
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
print(f"{len(corpus)} extraits -> {len(out)} passages, découpage par structure "
      f"({out['position'].str.contains('tableau').sum()} passages contenant un tableau)")
print(out.head(4).to_string(max_colwidth=70))
