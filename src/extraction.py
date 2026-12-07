"""Extraction du texte des PDF (PyMuPDF), nettoyage et controle qualite."""
import re
import collections
import unicodedata
import pandas as pd
import pymupdf
from . import config


# ---------- extraction brute ----------
def page_text_plain(page) -> str:
    return page.get_text("text", sort=True)


def page_text_rows(page, y_tol: float = 3.0, gap: float = 14.0) -> str:
    """Reconstitue des lignes : les mots a la meme hauteur restent ensemble,
    les colonnes de tableau sont separees par ' | '."""
    words = page.get_text("words")
    if not words:
        return ""
    words.sort(key=lambda w: ((w[1] + w[3]) / 2, w[0]))
    lines, cur = [], [words[0]]
    cur_y = (words[0][1] + words[0][3]) / 2
    for w in words[1:]:
        yc = (w[1] + w[3]) / 2
        if abs(yc - cur_y) <= y_tol:
            cur.append(w)
        else:
            lines.append(cur)
            cur, cur_y = [w], yc
    lines.append(cur)
    out = []
    for ln in lines:
        ln.sort(key=lambda w: w[0])
        s, prev = ln[0][4], ln[0]
        for w in ln[1:]:
            s += (" | " if w[0] - prev[2] > gap else " ") + w[4]
            prev = w
        out.append(s)
    return "\n".join(out)


def extract_pdf_raw(pdf_path, mode: str = None) -> list:
    mode = mode or config.EXTRACTION_MODE
    fn = page_text_rows if mode == "rows" else page_text_plain
    with pymupdf.open(pdf_path) as doc:
        return [fn(p) for p in doc]


# ---------- nettoyage ----------
_PAGE_NUM = re.compile(r"^(page\s*)?\d{1,3}(\s*(of|/)\s*\d{1,3})?$|^[-–—]\s*\d{1,3}\s*[-–—]$", re.I)


def _lines(text):
    return [l.strip() for l in text.splitlines() if l.strip()]


def find_repeated_lines(raw_pages, ratio=None, min_pages=None, zone=4):
    """Lignes (courtes) qui reviennent en haut/bas de page sur une grande part des pages."""
    ratio = config.REPEAT_RATIO if ratio is None else ratio
    min_pages = config.MIN_PAGES_FOR_REPEAT if min_pages is None else min_pages
    if len(raw_pages) < min_pages:
        return set()
    c = collections.Counter()
    for t in raw_pages:
        ls = _lines(t)
        edge = set(ls[:zone]) | set(ls[-zone:])
        for l in edge:
            if len(l) < 120:
                c[l] += 1
    thr = max(3, ratio * len(raw_pages))
    return {l for l, n in c.items() if n >= thr}


def clean_page_text(text: str, repeated=frozenset()) -> str:
    """Nettoie sans toucher aux chiffres, dates, $, %, parentheses."""
    text = unicodedata.normalize("NFKC", text)           # ligatures (fi), espaces insecables
    text = text.replace("\u00ad", "").replace("\ufffd", "")
    ls = _lines(text)
    ls = [l for l in ls if l not in repeated]
    # numeros de page isoles, seulement aux extremites de la page
    while ls and _PAGE_NUM.match(ls[-1]):
        ls.pop()
    while ls and _PAGE_NUM.match(ls[0]):
        ls.pop(0)
    out = "\n".join(re.sub(r"[ \t]+", " ", l) for l in ls)
    return re.sub(r"\n{3,}", "\n\n", out).strip()


def page_quality(text: str) -> dict:
    n = len(text)
    alnum = sum(ch.isalnum() for ch in text)
    return {
        "n_chars": n,
        "n_words": len(text.split()),
        "ratio_alnum": round(alnum / n, 3) if n else 0.0,
        "n_numbers": len(re.findall(r"\d[\d,\.]*", text)),
        "is_empty": n < 30,
    }


# ---------- corpus ----------
def extract_corpus(pdf_paths, mode=None, verbose=True):
    """Retourne (pages_df, repeated_by_doc). pages_df : doc_id, source, page (0-based), page_label (1-based), text."""
    rows, repeated_by_doc = [], {}
    for k, pdf in enumerate(pdf_paths, 1):
        try:
            raw = extract_pdf_raw(pdf, mode)
        except Exception as e:                       # PDF corrompu : on continue
            print(f"[ERREUR] {pdf.name}: {e}")
            continue
        rep = find_repeated_lines(raw)
        repeated_by_doc[pdf.stem] = sorted(rep)
        for i, t in enumerate(raw):
            txt = clean_page_text(t, rep)
            rows.append({"doc_id": pdf.stem, "source": pdf.name, "page": i,
                         "page_label": i + 1, "text": txt, **page_quality(txt)})
        if verbose:
            print(f"[{k}/{len(pdf_paths)}] {pdf.name}: {len(raw)} pages, {len(rep)} lignes repetees retirees")
    return pd.DataFrame(rows), repeated_by_doc
