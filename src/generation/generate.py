"""generate(question, passages) -> {"answer": "...", "cited_ids": [...]}  (contrat avec la personne B)

passages : liste de dicts (sortie de retrieve) avec au moins passage_id et text ;
           doc_id, page / page_label / position, source, corpus, score sont utilises s'ils existent.
cited_ids : TOUS les identifiants cites par le modele, meme inventes : la verification est faite par B.
"""
import re
import time
from . import config, llm_client
from .prompt import SYSTEM_PROMPTS, NO_ANSWER, build_user_prompt

_BRACKET = re.compile(r"\[([^\[\]\n]+)\]")


def is_abstention(answer: str) -> bool:
    return NO_ANSWER.lower().rstrip(".") in answer.lower()


def extract_cited_ids(answer: str) -> list:
    """Identifiants entre crochets (formats FB_000123 ou finqa::000000025::c0), sans doublon, dans l'ordre.
    '[A, B]' donne A et B."""
    ids = []
    for group in _BRACKET.findall(answer):
        for part in re.split(r"\s*[;,]\s*", group.strip()):
            if part and part not in ids:
                ids.append(part)
    return ids


def generate(question: str, passages: list, prompt_version: str = None,
             provider: str = None, model: str = None) -> dict:
    version = prompt_version or config.PROMPT_VERSION
    messages = [{"role": "system", "content": SYSTEM_PROMPTS[version]},
                {"role": "user", "content": build_user_prompt(question, passages)}]
    t0 = time.time()
    answer = llm_client.chat(messages, provider=provider, model=model)
    abstained = is_abstention(answer)
    return {
        "answer": answer,
        "cited_ids": [] if abstained else extract_cited_ids(answer),
        "abstained": abstained,                      # champs en plus du contrat, utiles pour l'interface
        "meta": {"provider": provider or config.PROVIDER,
                 "model": model or config.default_model(provider),
                 "prompt_version": version, "latency_s": round(time.time() - t0, 2)},
    }
