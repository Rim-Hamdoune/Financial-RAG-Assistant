"""Vérification des citations de la réponse (personne B).

Le sujet demande de vérifier que les références affichées correspondent bien aux passages
transmis au modèle. Un LLM peut en effet :
  - citer un identifiant qu'il n'a jamais reçu (citation inventée) ;
  - ne citer aucun passage ;
  - mal recopier un identifiant.

    find_cited_ids(answer)                    -> identifiants trouvés dans le texte de la réponse
    check_citations(cited_ids, passages_sent) -> bilan : citations valides, inventées, passages non cités
"""
import re

# Formats d'identifiants des deux corpus : FB_000123, finqa::000000025, finqa::000000025::c1
ID_PATTERN = re.compile(r"FB_\d{6}|finqa::\d{9}(?:::c\d+)?")


def find_cited_ids(answer: str) -> list[str]:
    """Identifiants de passages présents dans la réponse, dans l'ordre, sans doublon."""
    seen = []
    for m in ID_PATTERN.findall(answer or ""):
        if m not in seen:
            seen.append(m)
    return seen


def check_citations(cited_ids, passages_sent: list[dict]) -> dict:
    """Compare les identifiants cités aux passages réellement transmis au modèle."""
    sent = [p["passage_id"] for p in passages_sent]
    cited = list(dict.fromkeys(cited_ids or []))
    valid = [c for c in cited if c in sent]
    invented = [c for c in cited if c not in sent]
    return {
        "valid": valid,                                   # cités ET transmis : OK
        "invented": invented,                             # cités mais jamais transmis : problème
        "not_cited": [s for s in sent if s not in cited],  # transmis mais non utilisés
        "ok": bool(valid) and not invented,
    }


def describe(check: dict, abstained: bool = False) -> str:
    """Résumé en une ligne, pour l'affichage et le tableau des tests."""
    if check["invented"]:
        return f"ATTENTION : citation(s) inventée(s) {', '.join(check['invented'])}"
    if not check["valid"]:
        return ("Aucune citation : normal, le modèle s'abstient" if abstained
                else "ATTENTION : réponse donnée sans citer aucun passage")
    return f"{len(check['valid'])} citation(s), toutes présentes dans les passages transmis"
