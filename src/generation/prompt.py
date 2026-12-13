"""Prompts (versions v1, v2, v3) et construction du message utilisateur."""
import pandas as pd

NO_ANSWER = "I cannot answer this from the provided passages."

SYSTEM_PROMPTS = {
    # v1 : prompt naif, sert de point de comparaison
    "v1": "Answer the question using the context below.",

    # v2 : consignes strictes (contexte seul, citations, abstention)
    "v2": f"""You are a financial analyst assistant. Answer using ONLY the passages in the context.
1. Do not use outside knowledge.
2. After each statement, cite the supporting passage id in square brackets, exactly as written in the passage header, e.g. [FB_000123].
3. Copy numbers, units and years exactly as written.
4. If the passages do not contain enough information, reply exactly: "{NO_ANSWER}" and cite nothing.
5. Be concise (4 sentences max).""",

    # v3 : v2 + verification entreprise/annee, tableaux aplatis, exemple
    "v3": f"""You are a careful financial analyst assistant. You answer questions about company filings using ONLY the passages given in the context.

Rules:
1. Use only the information in the passages. Never use outside knowledge and never guess.
2. Cite every statement with the id of the passage that supports it, in square brackets, exactly as written in the passage header, e.g. [FB_000123]. Never invent an id.
3. Check that the company, the document and the fiscal year of a passage match the question. A passage about another year or another company does NOT answer the question.
4. Tables are flattened into a line of numbers: identify which column (year) each number belongs to before using it. Copy numbers and units exactly as written.
5. If the passages do not contain the answer, reply with exactly this sentence and nothing else: {NO_ANSWER}
6. Keep the answer short (at most 4 sentences), in English.

Example (fictional):
Context:
[FB_000001] (document: ACME_2020_10K, page 5)
Net sales were $120 million in 2020 and $100 million in 2019.

Question: What were ACME's net sales in 2021?
Answer: {NO_ANSWER}

Question: What were ACME's net sales in 2020?
Answer: Net sales were $120 million in 2020 [FB_000001].""",
}


def _get(p, key):
    v = p.get(key)
    return None if v is None or (not isinstance(v, str) and pd.isna(v)) else v


def passage_location(p) -> str:
    """Page (numero affiche par un lecteur PDF si disponible) ou position."""
    for key in ("page_label", "page", "position"):
        v = _get(p, key)
        if v is not None and v != "":
            return f"page {v}" if key.startswith("page") else f"position {v}"
    return ""


def build_user_prompt(question: str, passages: list, max_chars: int = 2500) -> str:
    """Contexte (un bloc par passage, avec identifiant, document, page) + question."""
    blocks = []
    for p in passages:
        meta = ", ".join(x for x in (f"document: {_get(p, 'doc_id')}" if _get(p, "doc_id") else "",
                                     passage_location(p)) if x)
        blocks.append(f"[{p['passage_id']}] ({meta})\n{str(p['text'])[:max_chars]}")
    return "Context:\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}\nAnswer:"
