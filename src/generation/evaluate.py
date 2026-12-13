"""Execute les cas de test pour plusieurs versions du prompt et calcule les indicateurs.
Usage : python -m src.generation.evaluate --versions v1 v2 v3 [--provider mock] [--model NOM]
Resultat : results/prompt_tests.csv (colonne manual_correct a remplir a la main)."""
import argparse
import re
import time
import pandas as pd
from . import config
from .cases import build_cases
from .generate import generate


def _norm(s):
    return re.sub(r"[,$\s]", "", str(s).lower())


def run_case(case, version, provider=None, model=None) -> dict:
    ids_given = [p["passage_id"] for p in case["passages"]]
    out = generate(case["question"], case["passages"], prompt_version=version, provider=provider, model=model)
    cited, abst = out["cited_ids"], out["abstained"]
    invented = [c for c in cited if c not in ids_given]
    expect = case["expected_contains"]
    auto = None if (not expect or case["expected_behavior"] != "answer") else \
        any(_norm(e) in _norm(out["answer"]) for e in expect)
    behavior_ok = abst if case["expected_behavior"] == "abstain" else (not abst)
    return {
        "prompt_version": version, "model": out["meta"]["model"], "provider": out["meta"]["provider"],
        "case_id": case["id"], "category": case["category"], "question": case["question"],
        "expected_behavior": case["expected_behavior"], "answer": out["answer"],
        "cited_ids": ";".join(cited), "n_invented_ids": len(invented), "abstained": abst,
        "ok_behavior": behavior_ok,
        "ok_citations": (len(cited) > 0 and not invented) if case["expected_behavior"] == "answer" and not abst else None,
        "auto_correct": auto, "latency_s": out["meta"]["latency_s"], "manual_correct": "",
    }


def evaluate(versions, cases=None, provider=None, model=None, pause=None, save=True) -> pd.DataFrame:
    cases = cases or build_cases()
    pause = config.PAUSE_S if pause is None else pause
    rows = []
    for v in versions:
        for c in cases:
            rows.append(run_case(c, v, provider, model))
            if (provider or config.PROVIDER) != "mock":
                time.sleep(pause)                    # respecte la limite de requetes par minute
    df = pd.DataFrame(rows)
    if save:
        config.RESULTS_DIR.mkdir(exist_ok=True)
        df.to_csv(config.PROMPT_TESTS_CSV, index=False, encoding="utf-8-sig")
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Un tableau par version du prompt : les 4 points du sujet."""
    out = []
    for v, g in df.groupby("prompt_version", sort=True):
        ans = g[g.expected_behavior == "answer"]
        abst = g[g.expected_behavior == "abstain"]
        answered = ans[~ans.abstained.astype(bool)]
        auto = ans[ans.auto_correct.notna()]
        out.append({
            "prompt": v, "cas": len(g),
            "ids inventes (total)": int(g.n_invented_ids.sum()),
            "citations valides (reponses)": f"{answered.ok_citations.astype(bool).mean():.0%}" if len(answered) else "-",
            "bonne valeur (auto)": f"{auto.auto_correct.astype(bool).mean():.0%}" if len(auto) else "-",
            "refus a tort": f"{ans.abstained.astype(bool).mean():.0%}" if len(ans) else "-",
            "abstention correcte": f"{abst.abstained.astype(bool).mean():.0%}" if len(abst) else "-",
            "latence moy. (s)": round(g.latency_s.mean(), 1),
        })
    return pd.DataFrame(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--versions", nargs="+", default=["v1", "v2", "v3"])
    ap.add_argument("--provider", default=None)
    ap.add_argument("--model", default=None)
    a = ap.parse_args()
    res = evaluate(a.versions, provider=a.provider, model=a.model)
    print(summarize(res).to_string(index=False))
    print("->", config.PROMPT_TESTS_CSV)
