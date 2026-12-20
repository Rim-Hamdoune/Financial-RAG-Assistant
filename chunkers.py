"""Stratégies de découpage (chunking) d'un texte en passages.

Chaque stratégie est une fonction : elle reçoit un texte et renvoie la liste de ses morceaux.
Les 4 méthodes comparées par 06_compare.py sont regroupées dans DECOUPAGES :

    recursif_300    récursif : coupe d'abord aux sauts de ligne, puis aux fins de phrase, puis entre les lignes
                    d'un tableau, puis aux espaces, jusqu'à des morceaux de 300 mots au plus
    structure_300   basé sur la structure : phrases entières, et chaque tableau gardé en un seul morceau
                    avec sa légende
    semantique      sémantique : coupe là où le sens change, mesuré par les embeddings des phrases voisines
    agentique       agentique : un LLM lit le texte, choisit où couper et donne un titre à chaque morceau

Structure d'un texte FinQA : des phrases (une par ligne, finissant par « . »), puis UN tableau écrit
[['', '2014', '2015'], ['net revenue', '$ 5735', '$ 5829'], ...], précédé de sa légende, puis d'autres phrases.

Ce fichier contient aussi le nettoyage du texte FinQA (clean) et les fenêtres de mots (windows,
chunk_window), utilisés par 02_prepare_finqa.py pour le découpage actuel du projet et en dernier recours
par les méthodes ci-dessus (une phrase trop longue, par exemple).
"""
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np

# ================================================================ nettoyage (FinQA)
# FinQA contient des caractères Unicode mal convertis en leur code hexadécimal :
# 2019 = apostrophe ’, 201c / 201d = guillemets “ ”, 2022 = puce •.
# On ne remplace que dans des contextes sans ambiguïté, pour ne pas toucher aux années.
UNICODE_FIXES = [
    (re.compile(r"(\w) ?2019(s|t|ll|re|ve|d|m)\b"), r"\1'\2"),   # management 2019s -> management's
    (re.compile(r"201c(?=\w)"), '"'),                               # 201cetex -> "etex
    (re.compile(r"(?<=\w) ?201d"), '"'),                            # etex 201d -> etex"
    (re.compile(r"(^|\n)2022 (?=[a-z$(])"), r"\1- "),               # puce en début de ligne
]


def clean(text: str) -> str:
    for pattern, repl in UNICODE_FIXES:
        text = pattern.sub(repl, text)
    return text


def n_words(text: str) -> int:
    return len(text.split())


# ================================================================ outil : fenêtres de mots (découpage actuel du projet)
def windows(words, size=300, overlap=50):
    """Fenêtres glissantes : `size` mots, chaque fenêtre reprend les `overlap` derniers mots de la précédente."""
    step = size - overlap
    for start in range(0, max(len(words) - overlap, 1), step):
        yield words[start:start + size]


def chunk_window(text: str, size: int = 300, overlap: int = 50) -> list[str]:
    """Découpe en fenêtres de mots, sans regarder le contenu ; un texte assez court reste entier."""
    words = text.split()
    if len(words) <= size:
        return [text]
    return [" ".join(w) for w in windows(words, size, overlap)]


# ================================================================ 1. récursif
# Séparateurs du plus « fort » au plus « faible » : saut de ligne, fin de phrase, ligne de tableau, espace.
RECURSIVE_SEPARATORS = ["\n", " . ", "], [", " "]


def _split_recursive(text: str, separators: list[str], size: int) -> list[str]:
    """Coupe avec le premier séparateur ; un morceau encore trop long est recoupé avec le séparateur suivant."""
    if n_words(text) <= size:
        return [text]
    if not separators:
        return chunk_window(text, size, 0)
    sep, rest = separators[0], separators[1:]
    parts = [p for p in re.split(f"(?<={re.escape(sep)})", text) if p.strip()]
    out = []
    for p in parts:
        out.extend(_split_recursive(p, rest, size) if n_words(p) > size else [p])
    return out


def chunk_recursive(text: str, size: int = 300, overlap: int = 50) -> list[str]:
    """Découpe récursive, puis regroupement des morceaux jusqu'à `size` mots.
    Chaque passage reprend la fin du précédent (environ `overlap` mots, en morceaux entiers)."""
    if n_words(text) <= size:
        return [text]
    pieces = _split_recursive(text, RECURSIVE_SEPARATORS, size)
    chunks, current = [], []
    for p in pieces:
        if current and n_words(" ".join(current + [p])) > size:
            chunks.append(" ".join(current))
            tail = []                                   # chevauchement : derniers morceaux, jusqu'à `overlap` mots
            for q in reversed(current):
                if n_words(" ".join([q] + tail)) > overlap:
                    break
                tail.insert(0, q)
            current = tail if n_words(" ".join(tail + [p])) <= size else []
        current.append(p)
    if current:
        chunks.append(" ".join(current))
    return [c.strip() for c in chunks]


# ================================================================ 2. basé sur la structure
_TABLE = re.compile(r"\[\[.*?\]\]", re.S)
_ROW = re.compile(r"\[[^\[\]]*\]")


def structure_units(text: str) -> list[tuple[str, str]]:
    """Découpe le texte en unités de structure : ('phrase', …) ou ('tableau', légende + tableau).
    La légende d'un tableau = la ligne juste avant lui (ex. « amount ( in millions ) . »)."""
    units = []
    pos = 0
    for m in _TABLE.finditer(text):
        before = [l.strip() for l in text[pos:m.start()].splitlines() if l.strip()]
        caption = before.pop() if before and n_words(before[-1]) <= 40 else ""
        units += [("phrase", l) for l in before]
        units.append(("tableau", f"{caption} {m.group(0)}".strip()))
        pos = m.end()
    units += [("phrase", l.strip()) for l in text[pos:].splitlines() if l.strip()]
    return units


def _split_table(table: str, max_words: int) -> list[str]:
    """Un tableau trop long est coupé par groupes de lignes, en répétant la ligne d'en-tête."""
    m = _TABLE.search(table)
    caption, rows = table[:m.start()].strip(), _ROW.findall(m.group(0))
    header, body = rows[0], rows[1:]
    groups, current = [], []
    for r in body:
        if current and n_words(" ".join([caption, header] + current + [r])) > max_words:
            groups.append(current)
            current = []
        current.append(r)
    groups.append(current)
    return [f"{caption} [{', '.join([header] + g)}]".strip() for g in groups]


def _merge_small(chunks: list[str], min_words: int = 25) -> list[str]:
    """Un passage minuscule (une ligne isolée, une fin de texte) est rattaché à son voisin :
    seul, il serait trop pauvre pour être retrouvé et encombrerait les résultats."""
    out = []
    for c in chunks:
        if out and (n_words(c) < min_words or n_words(out[-1]) < min_words):
            out[-1] = f"{out[-1]} {c}"
        else:
            out.append(c)
    return out


def chunk_structure(text: str, max_words: int = 300) -> list[str]:
    """Respecte la structure du document : on ne coupe qu'entre deux phrases, et chaque tableau
    (avec sa légende) forme un passage à lui seul, découpé par lignes seulement s'il est trop long."""
    if n_words(text) <= max_words:
        return [text]
    chunks, current = [], []
    for kind, unit in structure_units(text):
        if kind == "tableau":
            if current:
                chunks.append(" ".join(current))
                current = []
            chunks.extend(_split_table(unit, max_words) if n_words(unit) > max_words else [unit])
        else:
            if current and n_words(" ".join(current + [unit])) > max_words:
                chunks.append(" ".join(current))
                current = []
            current.append(unit)
    if current:
        chunks.append(" ".join(current))
    return _merge_small(chunks)


# ================================================================ 3. sémantique
SEMANTIC_MODEL = "BAAI/bge-small-en-v1.5"   # modèle qui juge où le sens change (toujours le même)
_semantic_model = None


def _encode_units(units: list[str]) -> np.ndarray:
    global _semantic_model
    if _semantic_model is None:
        from sentence_transformers import SentenceTransformer
        _semantic_model = SentenceTransformer(SEMANTIC_MODEL)
    return _semantic_model.encode(units, normalize_embeddings=True, convert_to_numpy=True)


def chunk_semantic(text: str, max_words: int = 300, min_words: int = 40, percentile: int = 80) -> list[str]:
    """Coupe là où deux unités voisines (phrases, tableau) sont les moins proches par le sens.
    1. chaque unité devient un vecteur ;
    2. on mesure la distance de sens entre chaque unité et la suivante ;
    3. on coupe aux plus grands « sauts » de sens (au-delà du 80e centile des distances du texte) ;
    4. on garde les morceaux entre `min_words` et `max_words` mots."""
    if n_words(text) <= max_words:
        return [text]
    units = [u for _, u in structure_units(text)]
    if len(units) < 2:
        return chunk_window(text, max_words, 0)
    emb = _encode_units(units)
    distances = 1 - np.sum(emb[:-1] * emb[1:], axis=1)        # distance entre l'unité i et l'unité i+1
    seuil = np.percentile(distances, percentile)

    chunks, current = [], [units[0]]
    for i, unit in enumerate(units[1:]):
        rupture = distances[i] > seuil and n_words(" ".join(current)) >= min_words
        trop_long = n_words(" ".join(current + [unit])) > max_words
        if rupture or trop_long:
            chunks.append(" ".join(current))
            current = []
        current.append(unit)
    chunks.append(" ".join(current))
    chunks = _merge_small(chunks)
    # une unité seule plus longue que la limite (grand tableau) est recoupée
    return [c2 for c in chunks for c2 in (chunk_structure(c, max_words) if n_words(c) > max_words else [c])]


# ================================================================ 4. agentique (LLM)
AGENTIC_CACHE = Path(__file__).resolve().parent / "experiments" / "agentique_cache.json"
STATS = {"agentique_llm": 0, "agentique_cache": 0, "agentique_repli": 0}
_agentic_cache = None
LLM_INDISPONIBLE = False      # passe à True si le LLM refuse (quota dépassé, pas de connexion) : on arrête de l'appeler

AGENTIC_PROMPT = """You split a financial report excerpt into retrieval chunks.
The excerpt is given as numbered units (sentences or one table), with their word counts.
Group CONSECUTIVE units into chunks so that each chunk covers one topic.
Rules:
- every unit belongs to exactly one chunk, in order, with no gap;
- a chunk has at most {max_words} words (sum of its units);
- keep a table together with the sentences that introduce or explain it when possible;
- give each chunk a short title (max 12 words) that states the topic and, if the text says it, the company and the years.
Answer ONLY with JSON: {{"chunks": [{{"start": 1, "end": 4, "title": "..."}}, ...]}}"""


def _load_agentic_cache() -> dict:
    global _agentic_cache
    if _agentic_cache is None:
        _agentic_cache = json.loads(AGENTIC_CACHE.read_text(encoding="utf-8")) if AGENTIC_CACHE.exists() else {}
    return _agentic_cache


def agentique_en_cache(text: str) -> bool:
    """Vrai si le LLM a déjà découpé ce texte (ou s'il est assez court pour ne pas avoir besoin du LLM)."""
    return hashlib.sha1(text.encode()).hexdigest()[:16] in _load_agentic_cache()


def _valid_plan(plan, units: list[str], max_words: int) -> bool:
    """Le plan du LLM doit couvrir toutes les unités, dans l'ordre, sans trou ni morceau beaucoup trop long."""
    try:
        expected = 1
        for c in plan:
            s, e = int(c["start"]), int(c["end"])
            if s != expected or e < s or e > len(units):
                return False
            if n_words(" ".join(units[s - 1:e])) > max_words * 1.2:
                return False
            expected = e + 1
        return expected == len(units) + 1
    except (TypeError, KeyError, ValueError):
        return False


def _set_unavailable(error) -> None:
    global LLM_INDISPONIBLE
    LLM_INDISPONIBLE = True
    print(f"\n    LLM indisponible : {error}\n    Les extraits restants utilisent le découpage par structure (repli)."
          " Relancer plus tard : seuls les extraits manquants seront redemandés.", flush=True)


def chunk_agentic(text: str, max_words: int = 300) -> list[str]:
    """Un LLM (celui de la partie génération, réglé dans .env) décide où couper et donne un titre à chaque
    passage ; le titre est ajouté en tête du passage (métadonnée). Les réponses sont mises en cache dans
    experiments/agentique_cache.json : chaque texte n'est envoyé qu'une fois au LLM.
    Si la réponse du LLM est inutilisable, on se rabat sur le découpage par structure (compté dans STATS)."""
    if n_words(text) <= max_words:
        return [text]
    units = [u for _, u in structure_units(text)]
    cache = _load_agentic_cache()
    key = hashlib.sha1(text.encode()).hexdigest()[:16]

    if key in cache:
        STATS["agentique_cache"] += 1
        plan = cache[key]["chunks"]
    elif LLM_INDISPONIBLE:
        plan = None
    else:
        from src.generation import config as gen_config, llm_client
        listing = "\n".join(f"{i}. ({n_words(u)} words) {u}" for i, u in enumerate(units, 1))
        messages = [{"role": "system", "content": AGENTIC_PROMPT.format(max_words=max_words)},
                    {"role": "user", "content": listing}]
        try:
            answer = llm_client.chat(messages, temperature=0, max_tokens=1500)
        except RuntimeError as e:                        # quota dépassé, connexion perdue...
            _set_unavailable(e)
            STATS["agentique_repli"] += 1
            return chunk_structure(text, max_words)
        STATS["agentique_llm"] += 1
        try:
            plan = json.loads(answer[answer.index("{"):answer.rindex("}") + 1])["chunks"]
        except (ValueError, KeyError):
            plan = None
        if _valid_plan(plan, units, max_words):
            cache[key] = {"chunks": plan, "model": gen_config.default_model()}
            AGENTIC_CACHE.parent.mkdir(parents=True, exist_ok=True)
            AGENTIC_CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=0), encoding="utf-8")
        time.sleep(gen_config.PAUSE_S)                       # respecter les limites de l'API gratuite

    if not _valid_plan(plan, units, max_words):
        STATS["agentique_repli"] += 1
        return chunk_structure(text, max_words)
    return [f"{c.get('title', '').strip()}\n{' '.join(units[int(c['start']) - 1:int(c['end'])])}".strip()
            for c in plan]


# ================================================================ les stratégies comparées
DECOUPAGES = {
    "recursif_300":   (chunk_recursive, {"size": 300, "overlap": 50}),
    "structure_300":  (chunk_structure, {"max_words": 300}),
    "semantique":     (chunk_semantic, {"max_words": 300}),
    "agentique":      (chunk_agentic, {"max_words": 300}),
}


def decouper(text: str, nom: str) -> list[str]:
    """Applique la stratégie `nom` à un texte."""
    fonction, reglages = DECOUPAGES[nom]
    return fonction(text, **reglages)
