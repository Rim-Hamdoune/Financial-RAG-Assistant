"""Prompts de la variante corrective (personne A) :
  juger(question, passages)    -> {"suffisant": bool, "raison": "..."}
  reformuler(question, raison) -> nouvelle question (str)
Quota Groq (100 requetes/jour) : mode 'hybride' = controle gratuit d'abord (annee / societe absentes des passages),
appel LLM seulement si ce controle ne tranche pas. reformuler() accepte use_llm=False (0 requete)."""
import json
import re
from ..graph import schema

JUGE_SYSTEM = """You review the retrieved passages of a financial question-answering system.
Decide whether the passages contain what is needed to answer the question.
Rules:
1. SUFFICIENT only if a passage gives the requested figure or fact for the SAME company, the SAME fiscal year and the SAME metric.
2. NOT sufficient if the passages are about another company or year, only mention the metric without the value, or the table columns are ambiguous.
3. Do not answer the question. Do not use outside knowledge.
4. If the question asks for a ratio, margin, average, growth or change, the passages are SUFFICIENT when they contain the underlying figures needed to compute it (e.g. net income and revenue for each requested year).
Reply with JSON only, no other text: {"suffisant": true or false, "raison": "one short sentence naming what is missing (company, year, metric or value)"}"""

REFORM_SYSTEM = """You rewrite a failed search query about financial reports (10-K, 10-Q).
Given the question and why the retrieved passages were insufficient, write ONE new standalone search query in English.
Keep the company and fiscal year exactly as asked. Use the standard financial term and add one different synonym
(e.g. revenue / net sales). Address the stated reason. Output only the query."""


def _fmt(passages, max_chars=1500):
    out = []
    for p in passages:
        loc = p.get("page_label", p.get("page", ""))
        out.append(f"[{p.get('passage_id', '?')}] (document: {p.get('doc_id', '?')}, page {loc})\n{str(p.get('text', ''))[:max_chars]}")
    return "\n\n".join(out)


def _is_mock(provider):
    from . import config
    return (provider or config.PROVIDER) == "mock"


def _chat(system, user, provider=None, model=None):
    from . import llm_client  # import tardif : le module se teste sans le reste du pack
    return llm_client.chat([{"role": "system", "content": system}, {"role": "user", "content": user}],
                           provider=provider, model=model)


def _parse(txt):
    m = re.search(r"\{.*\}", txt or "", re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if "suffisant" not in d:
        return None
    s = d["suffisant"]
    if isinstance(s, str):
        s = s.strip().lower() in ("true", "yes", "oui")
    return {"suffisant": bool(s), "raison": str(d.get("raison", "")).strip()}


def juger_heuristique(question, passages):
    """Controle gratuit. Renvoie un verdict 'insuffisant' sûr, ou None si on ne peut pas trancher."""
    if not passages:
        return {"suffisant": False, "raison": "no passage was retrieved"}
    docs = " ".join(str(p.get("doc_id", "")) for p in passages)
    blob = docs + " " + " ".join(str(p.get("text", "")) for p in passages)
    for y in schema.find_years(question):
        if str(y) not in blob:
            return {"suffisant": False, "raison": f"no passage mentions the year {y}"}
    for c in schema.find_companies(question):
        if schema.key(c) in schema.key(docs) or c.lower() in blob.lower():
            return None
        return {"suffisant": False, "raison": f"no passage comes from {c}"}
    return None


def juger(question, passages, provider=None, model=None, mode="hybride"):
    """mode : 'hybride' (defaut), 'llm' (toujours le LLM) ou 'heuristique' (0 requete)."""
    if mode in ("hybride", "heuristique"):
        h = juger_heuristique(question, passages)
        if h:
            return {**h, "source": "heuristique"}
        if mode == "heuristique":
            return {"suffisant": True, "raison": "no obvious mismatch (heuristic only)", "source": "heuristique"}
    if _is_mock(provider):  # le faux modele ne renvoie pas de JSON : on s'arrete au controle gratuit
        return {"suffisant": True, "raison": "mock provider: heuristic only", "source": "mock"}
    txt = _chat(JUGE_SYSTEM, f"Question: {question}\n\nPassages:\n{_fmt(passages)}\n\nJSON:", provider, model)
    d = _parse(txt)
    if d is None:  # sortie illisible : prudence, on declare insuffisant
        return {"suffisant": False, "raison": "the reviewer answer could not be parsed", "source": "llm"}
    return {**d, "source": "llm"}


def reformuler_sans_llm(question, raison=""):
    """Reformulation gratuite : societe + indicateur + UN synonyme distinct + annee + type de rapport."""
    comps, mets, years = schema.find_companies(question), schema.find_metrics(question), schema.find_years(question)
    if not mets:
        return question
    canon = mets[0][0]
    syn = next((a for a in schema.METRIC_ALIASES[canon]
                if schema.key(a) not in schema.key(canon) and schema.key(canon) not in schema.key(a)), None)
    parts = [comps[0] if comps else "", canon + (f" ({syn})" if syn else "")]
    if years:
        parts.append(f"fiscal year {years[0]}")
    parts.append("annual report 10-K")
    return " ".join(p for p in parts if p)


def reformuler(question, raison, provider=None, model=None, use_llm=True):
    if use_llm and not _is_mock(provider):
        try:
            q = _chat(REFORM_SYSTEM, f"Question: {question}\nWhy the passages were insufficient: {raison}\nNew query:", provider, model)
            q = (q or "").strip().strip('"').split("\n")[0]
            if q:
                return q
        except Exception:
            pass  # quota ou erreur : on retombe sur la version sans LLM
    return reformuler_sans_llm(question, raison)
