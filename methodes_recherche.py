"""Méthodes de recherche comparées par 06_compare.py (option --experience recherche).

    semantique            recherche dense : vecteurs (bge-small) + similarité cosinus  (méthode actuelle du projet)
    lexicale              BM25 : compte les mots exacts communs à la question et au passage,
                          en donnant plus de poids aux mots rares (« 2015 », « entergy ») qu'aux mots courants
    hybride               sémantique + lexicale : on fusionne les deux classements (Reciprocal Rank Fusion)
    contextuelle          on ajoute en tête de chaque passage un en-tête tiré de son document (les 30 premiers
                          mots de l'extrait, qui nomment souvent l'entreprise et la section), puis recherche
                          sémantique. Sans LLM : version simplifiée de la « contextual retrieval »,
                          appelée aussi « contextual chunk headers ».
    contextuelle_hybride  passages avec en-tête + recherche hybride

Méthode en option (pas dans l'expérience par défaut, car elle appelle le LLM, limité à 100 requêtes par jour) :
    contextuelle_llm      la version originale : le LLM écrit pour chaque passage une phrase de contexte
                          sur mesure. À lancer sur un sous-corpus : --methodes contextuelle_llm --extraits 80

Ce fichier contient les briques : BM25, la fusion des classements, la création des en-têtes et des contextes.
"""
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

METHODES = ["semantique", "lexicale", "hybride", "contextuelle", "contextuelle_hybride"]   # sans LLM
METHODES_OPTION = ["contextuelle_llm"]                                                      # appelle le LLM


# ================================================================ lexicale : BM25
def tokens(text: str) -> list[str]:
    """Découpe un texte en mots pour BM25 : minuscules, lettres et chiffres (« 2015 », « 5735 » restent des mots)."""
    return re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())


class BM25:
    """Index lexical : pour une question, donne un score à chaque passage selon les mots qu'ils partagent.
    Un mot rare dans le corpus (« vermont ») compte beaucoup plus qu'un mot fréquent (« the », « million »)."""

    def __init__(self, textes: list[str]):
        self.index = BM25Okapi([tokens(t) for t in textes])

    def search(self, questions: list[str], k: int) -> np.ndarray:
        """Indices des k passages les mieux notés, pour chaque question."""
        out = []
        for q in questions:
            scores = self.index.get_scores(tokens(q))
            top = np.argpartition(-scores, min(k, len(scores) - 1))[:k]
            out.append(top[np.argsort(-scores[top])])
        return np.array(out)


# ================================================================ hybride : fusion des classements
def rrf(classements: list[np.ndarray], k: int, constante: int = 60) -> np.ndarray:
    """Reciprocal Rank Fusion : un passage reçoit 1 / (60 + son rang) dans chaque classement, et on additionne.
    Avantage : on fusionne des rangs, pas des scores, donc pas besoin de rendre comparables
    les scores du cosinus (0 à 1) et ceux de BM25 (0 à 30 environ)."""
    fusion = []
    for lignes in zip(*classements):
        score = {}
        for ligne in lignes:
            for rang, idx in enumerate(ligne, 1):
                score[int(idx)] = score.get(int(idx), 0.0) + 1.0 / (constante + rang)
        fusion.append(sorted(score, key=score.get, reverse=True)[:k])
    return np.array(fusion)


# ================================================================ contextuelle : en-tête tiré du document (sans LLM)
def entete(extrait: str, n_mots: int = 30) -> str:
    """En-tête d'un extrait : ses 30 premiers mots, sans entrer dans un tableau.
    Dans FinQA, ils nomment souvent l'entreprise et la section (« visa inc . », « management's discussion
    and analysis … jpmorgan chase & co./2018 form 10-k »), information absente de la plupart des passages."""
    debut = extrait.split("[[")[0]
    return " ".join(debut.split()[:n_mots])


# ================================================================ contextuelle_llm : contexte écrit par le LLM (option)
CONTEXT_CACHE = Path(__file__).resolve().parent / "experiments" / "contextes_cache.json"
STATS = {"contexte_llm": 0, "contexte_cache": 0, "contexte_repli": 0}
_cache = None
LLM_INDISPONIBLE = False      # passe à True si le LLM refuse (quota dépassé, pas de connexion) : on arrête de l'appeler

CONTEXT_PROMPT = """You help a search engine. You receive a financial report excerpt and numbered chunks taken from it
(only the first words of each chunk are shown, to locate it in the excerpt).
For EACH chunk, write one short sentence (max 25 words) that situates the chunk within the excerpt:
which company, which report section or topic, and which years, when the excerpt states them.
Do not repeat the chunk. Answer ONLY with JSON: {"contexts": ["...", "...", ...]} with exactly one string per chunk, in order."""


def _load_cache() -> dict:
    global _cache
    if _cache is None:
        _cache = json.loads(CONTEXT_CACHE.read_text(encoding="utf-8")) if CONTEXT_CACHE.exists() else {}
    return _cache


def cle_contexte(extrait: str, morceaux: list[str]) -> str:
    return hashlib.sha1(("\n".join([extrait] + morceaux)).encode()).hexdigest()[:16]


def contexte_en_cache(extrait: str, morceaux: list[str]) -> bool:
    return cle_contexte(extrait, morceaux) in _load_cache()


def contextes_extrait(extrait: str, morceaux: list[str]) -> list[str]:
    """Une phrase de contexte par morceau d'un extrait : un seul appel au LLM par extrait, réponse mise en cache.
    Si la réponse est inutilisable, on utilise l'en-tête de l'extrait (compté dans STATS)."""
    cache = _load_cache()
    key = cle_contexte(extrait, morceaux)
    if key in cache:
        STATS["contexte_cache"] += 1
        return cache[key]

    global LLM_INDISPONIBLE
    if LLM_INDISPONIBLE:
        STATS["contexte_repli"] += 1
        return [entete(extrait)] * len(morceaux)

    from src.generation import config as gen_config, llm_client
    # pour économiser le quota de l'API, on ne renvoie que le début de chaque morceau (il est déjà dans l'extrait)
    listing = "\n".join(f"CHUNK {i}: {' '.join(m.split()[:30])} ..." for i, m in enumerate(morceaux, 1))
    messages = [{"role": "system", "content": CONTEXT_PROMPT},
                {"role": "user", "content": f"EXCERPT:\n{extrait}\n\n{listing}"}]
    try:
        answer = llm_client.chat(messages, temperature=0, max_tokens=1500)
    except RuntimeError as e:                            # quota dépassé, connexion perdue...
        LLM_INDISPONIBLE = True
        print(f"\n    LLM indisponible : {e}\n    Les extraits restants utilisent l'en-tête de l'extrait (repli)."
              " Relancer plus tard : seuls les extraits manquants seront redemandés.", flush=True)
        STATS["contexte_repli"] += 1
        return [entete(extrait)] * len(morceaux)
    STATS["contexte_llm"] += 1
    time.sleep(gen_config.PAUSE_S)                       # respecter les limites de l'API gratuite
    try:
        ctx = json.loads(answer[answer.index("{"):answer.rindex("}") + 1])["contexts"]
        ok = isinstance(ctx, list) and len(ctx) == len(morceaux) and all(isinstance(c, str) and c.strip() for c in ctx)
    except (ValueError, KeyError, TypeError):
        ok = False
    if not ok:
        STATS["contexte_repli"] += 1
        return [entete(extrait)] * len(morceaux)   # le repli n'est pas mis en cache : on réessaiera
    ctx = [c.strip() for c in ctx]
    cache[key] = ctx
    CONTEXT_CACHE.parent.mkdir(parents=True, exist_ok=True)
    CONTEXT_CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=0), encoding="utf-8")
    return ctx
