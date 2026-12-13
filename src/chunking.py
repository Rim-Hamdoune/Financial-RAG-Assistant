"""Decoupage des pages en passages (fenetre glissante, sans traverser les pages)."""
import re
import pandas as pd
from . import config

SECTION_RE = re.compile(r"^\s*(item\s+\d{1,2}[a-c]?\b[\.\:\-–— ]*.{0,80})$", re.I)


def detect_section(text: str, current):
    for line in text.splitlines()[:25]:
        m = SECTION_RE.match(line)
        if m:
            return re.sub(r"\s+", " ", m.group(1)).strip()[:90]
    return current


def split_words(words, size, overlap):
    step = size - overlap
    start = 0
    while True:
        yield words[start:start + size]
        if start + size >= len(words):
            break
        start += step


def chunk_pages(pages: pd.DataFrame, size=None, overlap=None, min_words=None) -> pd.DataFrame:
    size = size or config.CHUNK_WORDS
    overlap = config.OVERLAP_WORDS if overlap is None else overlap
    min_words = config.MIN_WORDS if min_words is None else min_words
    assert 0 <= overlap < size, "le chevauchement doit etre < taille"
    rows, n = [], 0
    for doc_id, g in pages.groupby("doc_id", sort=True):
        section, position = None, 0
        for _, p in g.sort_values("page").iterrows():
            section = detect_section(p["text"], section)
            words = p["text"].split()
            if not words:
                continue
            # une page un peu plus longue que `size` reste en un seul passage
            pieces = [words] if len(words) <= size + min_words else list(split_words(words, size, overlap))
            for w in pieces:
                n += 1
                rows.append({
                    "passage_id": f"{config.ID_PREFIX}_{n:06d}",
                    "text": " ".join(w),
                    "doc_id": doc_id,
                    "page": int(p["page"]),
                    "page_label": int(p["page_label"]),
                    "section": section,
                    "position": position,
                    "source": p.get("source", f"{doc_id}.pdf"),
                    "corpus": config.CORPUS_NAME,
                    "n_words": len(w),
                })
                position += 1
    return pd.DataFrame(rows)
