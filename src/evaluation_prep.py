"""Preparation des tests 1 a 3 et verification des resultats de la recherche."""
import re
import collections
import pandas as pd
from . import config
from .data_loading import get_evidence

_tok = lambda s: set(re.findall(r"[a-z0-9\.\$%]+", s.lower()))


def _overlap(evidence_text, page_text):
    ev = _tok(evidence_text)
    return len(ev & _tok(page_text)) / max(1, len(ev))


def calibrate_page_offset(questions, pages, max_checks=60):
    """Compare evidence_page_num au texte extrait : decalage 0, +1 ou -1 ?
    Retourne (offset_le_plus_frequent, Counter). offset = page_pdf_0based - evidence_page_num."""
    page_text = {(r.doc_id, r.page): r.text for r in pages.itertuples()}
    votes, checked = collections.Counter(), 0
    for _, row in questions.iterrows():
        for e in get_evidence(row):
            if e["page"] is None or not e["text"] or (e["doc_id"], e["page"]) not in page_text and \
               (e["doc_id"], e["page"] + 1) not in page_text and (e["doc_id"], e["page"] - 1) not in page_text:
                continue
            scores = {off: _overlap(e["text"], page_text.get((e["doc_id"], e["page"] + off), ""))
                      for off in (-1, 0, 1)}
            best = max(scores, key=scores.get)
            if scores[best] > 0.3:
                votes[best] += 1
            checked += 1
            if checked >= max_checks:
                break
        if checked >= max_checks:
            break
    return (votes.most_common(1)[0][0] if votes else 0), votes


def select_tests(questions, pages, passages, n=3, offset=0):
    """Choisit n questions sur des documents differents (types de questions varies si possible)."""
    available = set(passages.doc_id)
    cands = []
    for _, row in questions.iterrows():
        evs = [e for e in get_evidence(row) if e["doc_id"] in available and e["page"] is not None]
        if evs:
            cands.append((row, evs))
    chosen, used_docs, used_types, used_ids = [], set(), set(), set()
    for prefer_new_type in (True, False):
        for row, evs in cands:
            if len(chosen) == n:
                break
            doc, qtype, qid = evs[0]["doc_id"], row.get("question_type"), id(row)
            if doc in used_docs or qid in used_ids:
                continue
            if prefer_new_type and qtype in used_types:
                continue
            chosen.append((row, evs)); used_docs.add(doc); used_types.add(qtype); used_ids.add(qid)

    out = []
    for i, (row, evs) in enumerate(chosen, 1):
        doc = evs[0]["doc_id"]
        pages_pdf = sorted({e["page"] + offset for e in evs if e["doc_id"] == doc})
        sub = passages[(passages.doc_id == doc) & (passages.page.isin(pages_pdf))].copy()
        ev_text = " ".join(e["text"] for e in evs if e["doc_id"] == doc)
        sub["ov"] = sub.text.map(lambda t: _overlap(ev_text, t))
        best = sub.sort_values("ov", ascending=False).passage_id.head(1).tolist()
        out.append({
            "test": i,
            "financebench_id": row.get("financebench_id"),
            "question_type": row.get("question_type"),
            "question": row["question"],
            "expected_answer": row.get("answer"),
            "doc_id": doc,
            "expected_pages": ",".join(map(str, pages_pdf)),      # index 0-based du PDF
            "expected_passage_ids": ";".join(sub.passage_id),
            "best_passage_id": best[0] if best else "",
            "evidence_overlap": round(float(sub.ov.max()), 2) if len(sub) else 0.0,
            "top3_result": "",
            "result": "",
        })
    return pd.DataFrame(out)


def is_hit(test_row, retrieved) -> bool:
    """retrieved : liste (3 premiers) de dicts avec doc_id et page (ou passage_id).
    Succes si un resultat est sur le bon document ET une page de preuve."""
    pages = {int(p) for p in str(test_row["expected_pages"]).split(",") if p != ""}
    ids = set(str(test_row["expected_passage_ids"]).split(";"))
    for r in retrieved:
        if r.get("passage_id") in ids:
            return True
        if r.get("doc_id") == test_row["doc_id"] and r.get("page") in pages:
            return True
    return False


def to_markdown(tests: pd.DataFrame) -> str:
    head = "| Test | Question | Document attendu | Page attendue | Top 3 | Resultat |\n|---|---|---|---|---|---|\n"
    rows = [f"| {r.test} | {r.question} | {r.doc_id} | {r.expected_pages} | {r.top3_result} | {r.result} |"
            for r in tests.itertuples()]
    return head + "\n".join(rows) + "\n"
