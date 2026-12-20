"""Schema du graphe, harmonisation des noms (entreprises, indicateurs) et utilitaires de texte.
Semaine 3 - personne A. Etendez COMPANY_ALIASES / METRIC_ALIASES avec les societes de vos rapports."""
import re
import unicodedata

NODE_TYPES = ["Entreprise", "Rapport", "Section", "Indicateur", "Annee"]
REL_TYPES = ["PUBLIE", "CONTIENT", "DECLARE", "CONCERNE"]
# Entreprise -PUBLIE-> Rapport ; Rapport -CONTIENT-> Section ;
# Rapport -DECLARE-> Indicateur (valeur, annee) ; Indicateur -CONCERNE-> Annee

COMPANY_ALIASES = {
    "3M": ["3M Company", "MMM"],
    "Adobe": ["Adobe Inc", "ADBE"],
    "Amazon": ["Amazon.com", "AMZN"],
    "American Express": ["AmericanExpress", "AMEX", "AXP"],
    "Apple": ["Apple Inc", "AAPL"],
    "Microsoft": ["MSFT"],
    "Johnson & Johnson": ["JOHNSON&JOHNSON", "Johnson and Johnson", "J&J", "JNJ", "JnJ"],
    "Walmart": ["Wal-Mart", "WMT"],
    "Coca-Cola": ["Coca Cola", "The Coca-Cola Company", "KO"],
    "Boeing": ["BA"],
    "Nike": ["NKE"],
    "PepsiCo": ["Pepsi", "PEP"],
    "Costco": ["COST"],
    "Verizon": ["VZ"],
    "Lockheed Martin": ["LMT"],
    "General Mills": ["GIS"],
    "Corning": ["GLW"],
    "Best Buy": ["BBY"],
    "Amcor": ["AMCR"],
    # ajoutees (retours B) : toutes les entreprises du corpus FinanceBench ont maintenant un nom propre et des alias
    "Activision Blizzard": ["Activision", "ATVI"],
    "AES Corporation": ["AES"],
    "AMD": ["Advanced Micro Devices"],
    "American Water Works": ["American Water", "AWK"],
    "Block": ["Square", "Block Inc"],
    "CVS Health": ["CVS"],
    "eBay": ["EBAY"],
    "Foot Locker": ["FootLocker"],
    "Intel": ["INTC"],
    "JPMorgan": ["JPMorgan Chase", "JP Morgan", "JPM"],
    "Kraft Heinz": ["Kraft", "KHC"],
    "McDonalds": ["McDonald's", "MCD"],
    "MGM Resorts": ["MGM"],
    "Netflix": ["NFLX"],
    "Oracle": ["ORCL"],
    "Paypal": ["PayPal Holdings", "PYPL"],
    "Pfizer": ["PFE"],
    "PG&E Corporation": ["PG&E", "Pacific Gas and Electric"],
    "Salesforce": ["CRM"],
    "Ulta Beauty": ["Ulta"],
}

METRIC_ALIASES = {
    "revenue": ["revenue", "revenues", "net sales", "sales", "total revenue", "total net sales", "net revenues"],
    "capital expenditure": ["capital expenditure", "capital expenditures", "capex",
                            "purchases of property, plant and equipment",
                            "purchases of property and equipment", "additions to property and equipment"],
    "net income": ["net income", "net earnings", "net profit"],
    "operating income": ["operating income", "income from operations", "operating profit"],
    "gross profit": ["gross profit", "gross margin"],
    "total assets": ["total assets"],
    "total liabilities": ["total liabilities"],
    "cash and cash equivalents": ["cash and cash equivalents", "cash and equivalents"],
    "long-term debt": ["long-term debt", "long term debt"],
    "operating cash flow": ["net cash provided by operating activities", "cash flow from operations",
                            "operating cash flow", "cash provided by operations"],
    "depreciation and amortization": ["depreciation and amortization", "depreciation & amortization"],
    "earnings per share": ["earnings per share", "diluted eps", "eps"],
    "dividends": ["dividends paid", "dividends"],
    "inventories": ["inventories", "inventory"],
    "free cash flow": ["free cash flow", "fcf"],
}

_SUFFIX = re.compile(r"\b(inc|corp|corporation|company|co|ltd|plc|the)\b\.?")


def key(s: str) -> str:
    """Cle de comparaison : minuscules, sans suffixe juridique ni ponctuation ('3M Company' -> '3m')."""
    s = unicodedata.normalize("NFKC", str(s)).lower().replace("&", "and")
    s = _SUFFIX.sub(" ", s)
    return re.sub(r"[^a-z0-9]", "", s)


_COMPANY_KEYS = {key(a): c for c, al in COMPANY_ALIASES.items() for a in al + [c]}


def canon_company(raw: str) -> str:
    """'3M Company', 'MMM', '3M' -> '3M'. Societe inconnue : le nom nettoye."""
    return _COMPANY_KEYS.get(key(raw)) or str(raw).replace("_", " ").strip()


def _word_re(alias: str) -> re.Pattern:
    flags = 0 if len(alias) <= 3 else re.I  # les tickers courts (MMM, KO) restent sensibles a la casse
    return re.compile(r"(?<![A-Za-z0-9])" + re.escape(alias) + r"(?![A-Za-z0-9])", flags)


_COMPANY_RES = [(c, _word_re(a)) for c, al in COMPANY_ALIASES.items() for a in al + [c]]


def find_companies(text: str) -> list:
    out = []
    for c, rx in _COMPANY_RES:
        if rx.search(text) and c not in out:
            out.append(c)
    return out


_METRIC_LOOKUP = {a.lower(): c for c, al in METRIC_ALIASES.items() for a in al}
_METRIC_RE = re.compile(r"\b(" + "|".join(re.escape(a) for a in sorted(_METRIC_LOOKUP, key=len, reverse=True)) + r")\b", re.I)


def find_metrics(text: str) -> list:
    """[(indicateur_canonique, debut, fin), ...] dans l'ordre du texte."""
    return [(_METRIC_LOOKUP[m.group(1).lower()], m.start(), m.end()) for m in _METRIC_RE.finditer(text)]


def normalize_metric(label: str):
    """'Capex' -> 'capital expenditure' ; None si inconnu."""
    m = _METRIC_RE.search(label or "")
    return _METRIC_LOOKUP[m.group(1).lower()] if m else None


YEAR_RE = re.compile(r"(?<!\d)((?:19[89]\d|20[0-3]\d))(?!\d)")


def find_years(text: str) -> list:
    out = []
    for y in YEAR_RE.findall(text or ""):
        if int(y) not in out:
            out.append(int(y))
    return out


def make_id(type_: str, nom: str) -> str:
    return f"{type_.lower()}::{re.sub(r'[^a-z0-9]+', '-', str(nom).lower()).strip('-')}"


_DOC_RE = re.compile(r"^(?P<company>.+?)_(?P<year>(?:19|20)\d{2})(?:Q(?P<q>[1-4]))?_(?P<type>[A-Za-z0-9]+)$")
_FINQA_RE = re.compile(r"^(?P<company>[A-Za-z&.]+)/(?P<year>(?:19|20)\d{2})/")
_TYPES = {"10K": "10-K", "10Q": "10-Q", "8K": "8-K"}


def parse_doc_id(doc_id: str):
    """'3M_2018_10K' -> {company:'3M', year:2018, type:'10-K', nom:'3M 2018 10-K'}.
    Gere aussi les identifiants FinQA de la forme 'ADI/2009/page_49.pdf'. None si non reconnu."""
    d = str(doc_id).replace(".pdf", "")
    m = _DOC_RE.match(d)
    if m:
        typ = _TYPES.get(m["type"].upper(), m["type"].upper())
        q = f" Q{m['q']}" if m["q"] else ""
        comp = canon_company(m["company"])
        return {"company": comp, "year": int(m["year"]), "type": typ, "nom": f"{comp} {m['year']}{q} {typ}"}
    m = _FINQA_RE.match(d)
    if m:
        comp = canon_company(m["company"])
        return {"company": comp, "year": int(m["year"]), "type": "10-K", "nom": f"{comp} {m['year']} 10-K"}
    return None
