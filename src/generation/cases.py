"""Banc d'essai : cas de test construits a partir des tests de la semaine 1 (passages attendus).

Chaque cas : id, category, question, passages (liste de dicts), expected_behavior ('answer' | 'abstain'),
expected_contains (valeurs attendues dans la reponse, vide = verification manuelle), gold_ids.
Le LLM est ainsi teste SEUL, sans dependre de la qualite de la recherche.
"""
import glob
import json
import random
import re
import pandas as pd
from . import config

_tok = lambda s: set(re.findall(r"[a-z0-9\.\$%]+", str(s).lower()))


def load_all_passages() -> pd.DataFrame:
    """Tous les fichiers *passages*.parquet de data/processed (FinanceBench, et FinQA s'il est la)."""
    files = sorted(glob.glob(str(config.PROCESSED_DIR / "*passages*.parquet")))
    if not files:
        raise FileNotFoundError(f"Aucun *passages*.parquet dans {config.PROCESSED_DIR}")
    frames = [pd.read_parquet(f) for f in files]
    return pd.concat(frames, ignore_index=True).drop_duplicates("passage_id")


def _records(df):
    return [{k: (None if (not isinstance(v, str) and pd.isna(v)) else v) for k, v in r.items()}
            for r in df.to_dict("records")]


def _expected_numbers(answer) -> list:
    """Courte reponse chiffree -> valeurs a retrouver (sans virgule ni .00). Reponse longue -> [] (manuel)."""
    answer = str(answer)
    if len(answer) > 40:
        return []
    out = []
    for n in re.findall(r"\d[\d,]*\.?\d*", answer):
        n = n.replace(",", "")
        n = re.sub(r"\.0+$", "", n)
        if n:
            out.append(n)
    return out


def _case(cid, category, question, passages, behavior, contains=(), gold=()):
    return {"id": cid, "category": category, "question": question, "passages": passages,
            "expected_behavior": behavior, "expected_contains": list(contains), "gold_ids": list(gold)}


def build_cases(seed: int = 42) -> list:
    rng = random.Random(seed)
    allp = load_all_passages()
    by_id = allp.set_index("passage_id", drop=False)
    tests = pd.read_csv(config.FB_TESTS_CSV)
    cases = []

    def pick_gold(row, n=3):
        ids = [i for i in str(row["expected_passage_ids"]).split(";") if i in by_id.index]
        best = row["best_passage_id"]
        ref = _tok(f"{row['question']} {row['expected_answer']}")
        ids.sort(key=lambda i: -len(ref & _tok(by_id.loc[i, "text"])))
        keep = ([best] if best in ids else []) + [i for i in ids if i != best]
        return keep[:n]

    def distractors(doc_id, n=2):
        pool = allp[allp.doc_id != doc_id].passage_id.tolist()
        return rng.sample(pool, min(n, len(pool)))

    for _, row in tests.iterrows():
        t = int(row["test"])
        gold = pick_gold(row)
        if not gold:
            continue
        contains = _expected_numbers(row["expected_answer"])
        gold_p = _records(by_id.loc[gold])
        mixed = _records(by_id.loc[gold + distractors(row["doc_id"])])
        rng.shuffle(mixed)
        cases.append(_case(f"FB{t}_clean", "answerable", row["question"], gold_p, "answer", contains, gold))
        cases.append(_case(f"FB{t}_noisy", "answerable+bruit", row["question"], mixed, "answer", contains, gold))

        if t == 1:   # pieges construits a partir du test 1
            m = re.search(r"(FY)?((19|20)\d\d)", row["question"])
            if m:
                q = row["question"].replace(m.group(0), (m.group(1) or "") + str(int(m.group(2)) + 1), 1)
                cases.append(_case("TRAP_year", "abstain: mauvaise annee", q, gold_p, "abstain"))
            cases.append(_case("TRAP_retrieval_fail", "abstain: retrieval rate", row["question"],
                               _records(by_id.loc[distractors(row["doc_id"], 3)]), "abstain"))
        if t == 2:
            cases.append(_case("TRAP_offtopic", "abstain: hors sujet", "Who won the FIFA World Cup in 2018?",
                               gold_p, "abstain"))
        if t == 3:
            cases.append(_case("TRAP_future", "abstain: info future",
                               "What is the planned capital expenditure of the company for fiscal year 2030?",
                               gold_p, "abstain"))

    # cas ajoutes a la main (voir data/generation/manual_cases.json)
    if config.MANUAL_CASES_JSON.exists():
        for c in json.loads(config.MANUAL_CASES_JSON.read_text(encoding="utf-8")):
            ids = [i for i in c["passage_ids"] if i in by_id.index]
            cases.append(_case(c["id"], c.get("category", "manuel"), c["question"], _records(by_id.loc[ids]),
                               c.get("expected_behavior", "answer"), c.get("expected_contains", []),
                               c.get("gold_ids", ids)))
    return cases
