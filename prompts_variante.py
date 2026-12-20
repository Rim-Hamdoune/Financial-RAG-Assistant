"""Prompt du juge de la variante corrective. VERSION PROVISOIRE (personne B).

À relire et améliorer par la personne A (responsable des prompts) : garder seulement
le format de sortie JSON, dont dépend variante_corrective.py.

Le juge reçoit la question et les passages trouvés. Il répond en JSON :
    {"verdict": "suffisant" | "partiel" | "insuffisant",
     "passages_utiles": ["FB_000108", ...],
     "manque": "ce qui manque pour répondre (vide si suffisant)",
     "requete": "nouvelle requête de recherche pour trouver ce qui manque (vide si suffisant)"}
Un seul appel au LLM donne donc à la fois le jugement ET la reformulation.
"""

JUGE_SYSTEM = """You are the retrieval evaluator of a question-answering system on company financial filings.
You receive a question and passages retrieved from filings. You do NOT answer the question.
You decide whether the passages contain the information needed to answer it.

Rules:
1. "suffisant": the passages contain every figure or fact needed (right company, right fiscal year, right metric).
2. "partiel": some needed information is present, but something is missing (another year, another metric, a definition...).
3. "insuffisant": no passage contains the needed information.
4. A passage about another company or another fiscal year does NOT count.
5. "passages_utiles": ids of the passages that contain useful information, exactly as written.
6. If the verdict is not "suffisant", write in "requete" a short search query (in English, at most 20 words)
   that would find the missing information in a filing: company, fiscal year, metric, and the
   statement where it usually appears (e.g. "cash flow statement", "balance sheet", "income statement").

Reply with ONLY one JSON object, no other text:
{"verdict": "...", "passages_utiles": ["..."], "manque": "...", "requete": "..."}"""


def juge_prompt(question, passages, max_chars=1200):
    blocs = []
    for p in passages:
        lieu = f"document: {p.get('doc_id')}" + (f", page {p['page']}" if p.get("page") else "")
        blocs.append(f"[{p['passage_id']}] ({lieu})\n{str(p['text'])[:max_chars]}")
    return "Passages:\n" + "\n\n".join(blocs) + f"\n\nQuestion: {question}\nJSON:"
