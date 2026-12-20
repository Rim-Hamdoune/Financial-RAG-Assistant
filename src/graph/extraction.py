"""Extraction SANS LLM : valeurs d'indicateurs depuis le texte et les tableaux (FinanceBench aplati, FinQA).
Heuristique : on repere un indicateur, on lit les nombres qui le suivent (meme ligne, ou lignes suivantes
purement numeriques pour un tableau aplati) et on associe chaque nombre a une annee de l'en-tete du tableau."""
import re
from . import schema

NUM_RE = re.compile(r"\(?-?\$?\s?\d[\d,]*(?:\.\d+)?\)?")


def _numbers(s: str) -> list:
    out = []
    for m in NUM_RE.finditer(s):
        tok = m.group(0).strip().replace(" ", "").replace("$", "").rstrip(",.")  # "25," en fin de phrase -> "25"
        core = re.sub(r"[()$\-]", "", tok)
        if not core or re.fullmatch(r"(19|20)\d{2}", core):
            continue  # une annee n'est pas une valeur
        if tok.startswith("(") and core.isdigit() and len(core) <= 1:
            continue  # renvoi de note (1)
        if "," not in core and "." not in core and len(core) <= 2:
            continue  # 1 ou 2 chiffres : surtout des renvois de notes ou des numeros de page
        out.append(tok)
    return out


def _header_years(lines: list, i: int, back: int = 40) -> list:
    """Annees de la ligne d'en-tete la plus proche au-dessus de la ligne i (>= 2 annees)."""
    for j in range(i, max(-1, i - back), -1):
        ys = schema.find_years(lines[j])
        if len(ys) >= 2 and len(re.findall(r"[A-Za-z]", lines[j])) < 60:
            return re.findall(schema.YEAR_RE.pattern, lines[j])
    return []


def extract_declarations(text: str, doc_year=None, max_values: int = 4) -> list:
    """-> [{metric, valeur, annee, ligne}]. Utilisable pour FinanceBench et pour les tableaux FinQA
    (lignes 'label | 2018 | 2017' ou 'label  v1  v2')."""
    lines = [l.strip() for l in str(text).replace("\r", "").split("\n")]
    out, seen = [], set()
    for i, line in enumerate(lines):
        found = schema.find_metrics(line)
        if not found:
            continue
        canon, _, end = found[0]
        tail = line[end:]
        nums = _numbers(tail)
        if not nums:  # tableau aplati : valeurs sur les lignes suivantes
            for nxt in lines[i + 1:i + 4]:
                if not nxt:
                    continue
                if re.search(r"[A-Za-z]", nxt) or not _numbers(nxt):
                    break
                nums += _numbers(nxt)
        if not nums:
            continue
        sentence = len(re.findall(r"[A-Za-z]", line)) >= 40
        line_years = schema.find_years(tail)
        hdr = [int(y) for y in _header_years(lines, i)]
        if sentence and line_years:
            pairs = [(line_years[0], nums[0])]
        elif hdr:
            pairs = list(zip(hdr, nums))[:max_values]
        else:
            pairs = [(doc_year, nums[0])]
        for an, val in pairs:
            k = (canon, val, an)
            if k not in seen:
                seen.add(k)
                out.append({"metric": canon, "valeur": val, "annee": an, "ligne": line[:200]})
    return out
