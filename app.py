"""Interface utilisateur du RAG financier (personne B, semaine 3).

Lancement :  streamlit run app.py     (s'ouvre dans le navigateur, http://localhost:8501)

L'interface :
  - saisie d'une question (ou choix d'une question d'exemple) ;
  - choix de la configuration : RAG vectoriel, RAG hybride, RAG hybride avec variante corrective ;
    ou « comparer les 3 » (3 onglets, 3 fois plus de requêtes Groq) ;
  - chaîne complète : récupération -> contexte et prompt -> génération (rag_hybride.repondre) ;
  - affichage : réponse, vérification des citations, sources citées, passages (texte complet),
    relations du graphe exploitées (tableau + schéma), décisions de la variante, temps ;
  - indicateur de traitement et messages d'erreur ou d'informations insuffisantes ;
  - aide à la formulation : consignes, exemples, entreprises et années disponibles, et vérification
    immédiate de la question (entreprise, année, indicateur reconnus ; langue ; plusieurs informations),
    sans appel au LLM ;
  - chaque question est enregistrée dans results/traces/traces.jsonl.
"""
import json
import os
import re

import pandas as pd
import streamlit as st

from common import DEFAULT_K, ROOT

st.set_page_config(page_title="RAG financier", page_icon="📊", layout="wide")

CONFIGS = {
    "vectoriel": "RAG vectoriel (référence semaine 2)",
    "hybride": "RAG hybride (vecteur + graphe)",
    "hybride_variante": "RAG hybride + variante corrective",
}
FICHIER_QUESTIONS = ROOT / "questions_test.json"
EXEMPLES = [
    "What is the FY2018 capital expenditure amount (in USD millions) for 3M? Give a response to the "
    "question by relying on the details shown in the cash flow statement.",
    "Is 3M a capital-intensive business based on FY2022 data?",
    "Does 3M maintain a stable trend of dividend distribution?",
    "How did 3M's capital expenditure change between FY2017 and FY2018?",
    "What is the net change in net revenue during 2015 for Entergy Corporation?",
]


@st.cache_resource(show_spinner="Chargement du modèle d'embedding, de l'index et du graphe…")
def charger_chaine():
    """Chargé une seule fois : modèle, index FAISS, graphe, module de génération."""
    import rag_hybride
    from recherche_hybride import _graphe
    from retrieval import _retriever
    _retriever()
    g = _graphe()
    return rag_hybride, g


def questions_exemple():
    if FICHIER_QUESTIONS.exists():
        try:
            return [q["question"] for q in json.loads(FICHIER_QUESTIONS.read_text(encoding="utf-8"))]
        except (json.JSONDecodeError, KeyError, TypeError):
            pass
    return EXEMPLES


# ------------------------------------------------------------------ aide à la formulation
MOTS_FRANCAIS = {"quel", "quelle", "quels", "quelles", "combien", "est-ce", "les", "des", "du", "pour",
                 "entre", "chiffre", "affaires", "dépenses", "année", "entreprise", "comment", "pourquoi"}


@st.cache_data(show_spinner=False)
def catalogue(_graphe, chemin):
    """Entreprises du graphe et années des rapports disponibles (pour l'aide)."""
    g = _graphe.g
    lignes = []
    for n, d in g.nodes(data=True):
        if d["type"] != "entreprise":
            continue
        rapports = [g.nodes[v] for _, v, e in g.out_edges(n, data=True) if e["type"] == "PUBLIE"]
        annees = sorted({r.get("annee") for r in rapports if r.get("annee")})
        types = sorted({r.get("type_doc") for r in rapports if r.get("type_doc")})
        lignes.append({"Entreprise": d["nom"], "Autres noms": ", ".join(d.get("alias", [])[:3]),
                       "Années des rapports": ", ".join(str(a) for a in annees), "Types": ", ".join(types)})
    indicateurs = sorted(d["nom"] for _, d in g.nodes(data=True) if d["type"] == "indicateur")
    return pd.DataFrame(lignes).sort_values("Entreprise"), indicateurs


def verifier_question(graphe, question, corpus):
    """Conseils immédiats sur la question, sans appel au LLM : [(niveau, message)]."""
    q = question.strip()
    conseils = []
    mots = {m.strip("?,.!;:'").lower() for m in q.split()}
    if len(mots & MOTS_FRANCAIS) >= 2 or any(c in q for c in "éèàùç"):
        conseils.append(("warning", "La question semble écrite en français : les rapports sont en anglais, "
                                    "posez-la en anglais pour de meilleurs résultats."))
    if len(q.split()) < 5:
        conseils.append(("warning", "Question très courte : précisez l'entreprise, l'année et ce que vous cherchez."))
    if corpus == "finqa":
        conseils.append(("info", "Corpus FinQA : le graphe n'est pas utilisé. Reprenez les mots exacts du rapport "
                                 "(nom de l'entreprise, libellé du tableau, année)."))
        return conseils, None
    ent = graphe.entites(q)
    noms = {t: [graphe.g.nodes[n]["nom"] for n in ns] for t, ns in ent.items()}
    # années écrites dans la question, même si le corpus n'a aucun rapport pour elles
    noms["annee"] = sorted(set(re.findall(r"(?<!\d)((?:19|20)\d{2})(?!\d)", q)))
    if not noms["entreprise"]:
        conseils.append(("warning", "Aucune entreprise du corpus reconnue : citez son nom "
                                    "(voir la liste dans « Comment bien formuler votre question »)."))
    if not noms["annee"]:
        conseils.append(("warning", "Aucune année reconnue : ajoutez l'exercice, par exemple « FY2018 » ou « in 2022 »."))
    if noms["entreprise"] and noms["annee"]:
        for e in ent["entreprise"]:
            annees = {graphe.g.nodes[v].get("annee") for _, v, d in graphe.g.out_edges(e, data=True)
                      if d["type"] == "PUBLIE"}
            demandees = {int(a) for a in noms["annee"]}
            if not (demandees & annees) and not ({a - 1 for a in demandees} & annees):
                conseils.append(("warning", f"Pas de rapport {graphe.g.nodes[e]['nom']} pour "
                                            f"{', '.join(noms['annee'])} dans le corpus (rapports disponibles : "
                                            f"{', '.join(str(a) for a in sorted(annees))}). Le système risque de s'abstenir."))
    if not noms["indicateur"]:
        conseils.append(("info", "Aucun indicateur financier reconnu (revenue, net income, capital expenditure…) : "
                                 "la recherche reste possible, mais le graphe sera moins précis."))
    if len(noms["entreprise"]) > 1 or len(noms["annee"]) > 1:
        conseils.append(("info", "Question qui relie plusieurs informations (plusieurs entreprises ou années) : le "
                                 "système a 5 passages pour tout couvrir et s'abstient souvent. Pour un résultat plus "
                                 "sûr, posez une question par entreprise et par année."))
    return conseils, noms


def afficher_aide(graphe):
    with st.expander("💡 Comment bien formuler votre question", expanded=False):
        st.markdown(
            "**Une bonne question contient trois éléments :**\n"
            "1. **l'entreprise** : son nom ou son sigle (*3M*, *JPMorgan*, *JPM*) ;\n"
            "2. **l'exercice** : l'année des données (*FY2018*, *in 2022*) ;\n"
            "3. **ce que vous cherchez** : un indicateur précis (*capital expenditure*, *revenue*, "
            "*net income*, *dividends*…).\n\n"
            "**Conseils**\n"
            "- Écrivez **en anglais** : les rapports sont en anglais.\n"
            "- Posez **une seule information par question** ; pour comparer deux années ou deux entreprises, "
            "posez deux questions.\n"
            "- Le système répond **uniquement à partir des rapports** : pas de prévisions, pas de conseils "
            "d'investissement, pas d'entreprises absentes du corpus. Dans ces cas, il indique qu'il ne peut pas répondre.\n"
            "- Chaque réponse cite ses **sources** (document et page), consultables dans la liste des passages.")
        st.markdown("**Exemples**")
        st.markdown(
            "| ✅ Bien formulée | ❌ À éviter | Pourquoi |\n|---|---|---|\n"
            "| *What was 3M's capital expenditure in FY2018?* | *How much did they invest?* | entreprise et année manquantes |\n"
            "| *What was Boeing's total revenue in FY2022?* | *Quel est le chiffre d'affaires de Boeing ?* | en français, sans année |\n"
            "| *What was 3M's capex in FY2018?* puis *… in FY2022?* | *How did 3M's capex change between 2018 and 2022?* | deux informations à la fois |\n"
            "| *Does 3M maintain a stable trend of dividend distribution?* | *Should I buy 3M shares?* | conseil d'investissement |")
        tableau, indicateurs = catalogue(graphe, str(graphe.chemin))
        st.markdown(f"**Entreprises et années disponibles** ({len(tableau)} entreprises)")
        st.dataframe(tableau, hide_index=True, width="stretch", height=240)
        st.markdown("**Indicateurs reconnus par le graphe** : " + ", ".join(f"*{i}*" for i in indicateurs))


# ------------------------------------------------------------------ affichage d'un résultat
def schema_relations(relations):
    """Petit schéma des relations exploitées (format DOT, affiché par Streamlit)."""
    lignes = ['digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef3fb", '
              'fontname="Helvetica", fontsize=11]; edge [fontname="Helvetica", fontsize=9, color="#5b6b82"];']
    for r in relations:
        s, c = r["source"].replace('"', "'"), r["cible"].replace('"', "'")
        lignes.append(f'"{s}" -> "{c}" [label="{r["type"]}\\n{len(r["passage_ids"])} passage(s)"];')
    return "\n".join(lignes + ["}"])


def afficher_resultat(res):
    if res["erreur"]:
        msg = res["erreur"]
        if "RateLimit" in msg or "limite" in msg.lower() or "429" in msg:
            st.error(f"Limite de requêtes Groq atteinte. Réessayez plus tard.\n\n{msg}")
        elif "GROQ_API_KEY" in msg:
            st.error("Clé Groq absente : créez le fichier .env (voir .env.example).")
        else:
            st.error(f"Erreur pendant le traitement : {msg}")
        return

    check = res["check"]
    # 1. réponse
    st.markdown("#### Réponse")
    if res["abstained"]:
        st.warning(res["answer"] + "\n\nLe système juge que les passages trouvés ne permettent pas de répondre.")
    elif (res["meta"] or {}).get("partiel"):
        st.warning(res["answer"])
    else:
        st.success(res["answer"])
    from citations import describe
    ok = check.get("ok", True) or (res["abstained"] and not check.get("invented"))
    (st.caption if ok else st.error)(f"Vérification des citations : {describe(check, res['abstained'])}")

    s = res["secondes"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Récupération", f"{s.get('recuperation', 0)} s")
    c2.metric("Génération", f"{s.get('generation', 0)} s")
    c3.metric("Total", f"{s.get('total', 0)} s")
    c4.metric("Passages", len(res["passages"]))

    # 2. sources citées
    par_id = {p["passage_id"]: p for p in res["passages"]}
    if check["valid"]:
        st.markdown("#### Sources citées")
        for pid in check["valid"]:
            st.markdown(f"- **[{par_id[pid]['rank']}]** {par_id[pid]['reference']}  `{pid}`")
    if check.get("invented"):
        st.error(f"Identifiants cités mais absents des passages (inventés) : {', '.join(check['invented'])}")

    # 3. graphe
    tr = res["recherche"] or {}
    if tr.get("entites") is not None and res["config"] != "vectoriel":
        st.markdown("#### Graphe de connaissances")
        noms = {"entreprise": "Entreprise", "annee": "Année", "indicateur": "Indicateur"}
        ent = [f"{noms.get(t, t)} : **{', '.join(v)}**" for t, v in (tr.get("entites") or {}).items() if v]
        st.markdown("Entités reconnues : " + (" · ".join(ent) if ent else "aucune"))
        if tr.get("rapports"):
            st.markdown("Rapports retenus : " + ", ".join(f"`{r}`" for r in tr["rapports"]))
        if tr.get("remarque_graphe"):
            st.info(f"Graphe : {tr['remarque_graphe']}")
        if tr.get("relations"):
            with st.expander(f"Relations exploitées ({len(tr['relations'])})", expanded=True):
                st.graphviz_chart(schema_relations(tr["relations"]))
                st.dataframe(pd.DataFrame([{"source": r["source"], "relation": r["type"], "cible": r["cible"],
                                            "passages justificatifs": ", ".join(r["passage_ids"][:12])
                                            + (" …" if len(r["passage_ids"]) > 12 else "")}
                                           for r in tr["relations"]]), hide_index=True, width="stretch")
        if "candidats" in tr:
            st.caption(f"Recherche vectorielle : {tr.get('vecteur')} · candidats {tr['candidats']} · "
                       f"doublons supprimés {tr.get('doublons_supprimes')} · contexte {tr.get('mots_contexte')} mots")

    # 4. variante
    if res["decisions"]:
        st.markdown("#### Décisions de la variante corrective")
        for d in res["decisions"]:
            texte = f"**{d['etape']}. {d['action']}**"
            if "verdict" in d:
                texte += f" → `{d['verdict']}`"
                if d.get("manque"):
                    texte += f" — manque : {d['manque']}"
                if d.get("source") == "heuristique":
                    texte += " · contrôle gratuit, sans LLM"
            if d.get("requete") and d["action"] != "recherche hybride":
                texte += f"  \nrequête : *{d['requete']}*"
            st.markdown(texte)

    # 5. passages
    st.markdown("#### Passages transmis au modèle")
    for p in res["passages"]:
        cite = "✅ cité · " if p["passage_id"] in check["valid"] else ""
        utile = " · jugé utile" if p.get("utile") else ""
        titre = f"[{p['rank']}] {cite}{p['reference']} · {p.get('origine', '')}{utile} · score {p['score']:.3f}"
        with st.expander(titre):
            st.caption(f"{p['passage_id']} · source : {p.get('source')}")
            st.write(p["text"])


# ------------------------------------------------------------------ page
st.title("📊 Assistant RAG financier")
st.caption("FinQA + FinanceBench · bge-small + FAISS · graphe de connaissances · Groq gpt-oss-20b")

with st.sidebar:
    st.header("Configuration")
    mode = st.radio("Système", list(CONFIGS) + ["comparer"],
                    format_func=lambda c: CONFIGS.get(c, "Comparer les 3 configurations"))
    k = st.slider("Nombre de passages (k)", 3, 8, DEFAULT_K)
    corpus = st.selectbox("Corpus", ["tous", "financebench", "finqa"])
    fournisseur = os.getenv("LLM_PROVIDER") or "groq (fichier .env)"
    st.caption(f"LLM : {fournisseur}")
    if mode == "comparer":
        st.warning("Comparer les 3 configurations consomme environ 3 à 6 requêtes Groq (limite : 100 par jour).")

rag_hybride, graphe = charger_chaine()
with st.sidebar:
    st.caption(f"Graphe : {graphe.chemin.name} · {graphe.g.number_of_nodes()} noeuds · "
               f"{graphe.g.number_of_edges()} relations")

afficher_aide(graphe)
exemple = st.selectbox("Question d'exemple (facultatif)", ["—"] + questions_exemple())
question = st.text_area(
    "Votre question (en anglais)", value="" if exemple == "—" else exemple, height=90,
    placeholder="Ex. : What was 3M's capital expenditure in FY2018?",
    help="Indiquez l'entreprise, l'année (FY2018…) et l'information cherchée. Une seule information par question.")
if question.strip():
    conseils, noms = verifier_question(graphe, question, None if corpus == "tous" else corpus)
    if noms is not None:
        repere = lambda t, label: f"{label} : **{', '.join(noms[t])}** ✅" if noms[t] else f"{label} : ⚠️ non reconnue"
        st.caption(" · ".join([repere("entreprise", "Entreprise"), repere("annee", "Année"),
                               repere("indicateur", "Indicateur").replace("non reconnue", "non reconnu")]))
    for niveau, message in conseils:
        (st.warning if niveau == "warning" else st.info)(message)
lancer = st.button("Poser la question", type="primary", disabled=not question.strip())

if lancer:
    configs = list(CONFIGS) if mode == "comparer" else [mode]
    resultats = {}
    with st.status("Traitement en cours…", expanded=True) as statut:
        for c in configs:
            st.write(f"{CONFIGS[c]} : récupération, construction du contexte, génération…")
            resultats[c] = rag_hybride.repondre(question.strip(), c, k, None if corpus == "tous" else corpus)
        erreurs = [c for c, r in resultats.items() if r["erreur"]]
        statut.update(label="Terminé" + (f" ({len(erreurs)} erreur(s))" if erreurs else ""),
                      state="error" if erreurs else "complete", expanded=False)
    st.session_state["dernier"] = resultats
    st.session_state.setdefault("historique", []).insert(0, (question.strip(), configs))

if "dernier" in st.session_state:
    resultats = st.session_state["dernier"]
    if len(resultats) == 1:
        afficher_resultat(next(iter(resultats.values())))
    else:
        for onglet, (c, r) in zip(st.tabs([CONFIGS[c] for c in resultats]), resultats.items()):
            with onglet:
                afficher_resultat(r)

if st.session_state.get("historique"):
    with st.sidebar:
        st.header("Historique")
        for q, cs in st.session_state["historique"][:8]:
            st.caption(f"• {q[:70]}{'…' if len(q) > 70 else ''} ({', '.join(cs)})")
        st.caption("Traces complètes : results/traces/traces.jsonl")
