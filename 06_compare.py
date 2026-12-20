"""Étape 6 : comparer des modèles d'embeddings, des méthodes de découpage et des méthodes de recherche, sur FinQA.

Pourquoi FinQA : c'est le corpus dont on connaît la bonne réponse de chaque question (qrels),
et il est petit (380 extraits) : une configuration se calcule en quelques minutes.

Une « configuration » = un modèle d'embeddings + une méthode de découpage + une méthode de recherche.
Pour chacune, le script :
  1. découpe les 380 extraits FinQA (méthodes dans chunkers.py) ;
  2. prépare la recherche : vecteurs des passages (mis en cache) et/ou index BM25 (méthodes dans methodes_recherche.py) ;
  3. pose les 1 138 questions et regarde à quel rang arrive un passage du bon extrait ;
  4. note les résultats dans results/comparaison_embeddings_decoupage.csv.

Les expériences (on change UNE seule chose à la fois, le reste est fixé sur la référence) :
  python 06_compare.py --experience decoupage   # 4 découpages   (bge-small, recherche sémantique)
  python 06_compare.py --experience modeles     # 4 modèles      (découpage récursif, recherche sémantique)
  python 06_compare.py --experience recherche   # 5 recherches, sans LLM (bge-small, découpage récursif)
  python 06_compare.py --experience grille      # 4 modèles x 4 découpages, recherche sémantique (plusieurs heures)
Choisir à la main :  --modeles ...  --decoupages ...  --methodes ...
Test rapide sur 100 questions, sans enregistrer :  ajouter  --n 100

Sous-corpus (pour les méthodes qui appellent le LLM, limité à 100 requêtes par jour sur Groq) :
  ajouter  --extraits 80   -> seuls 80 extraits (et leurs questions) sont utilisés, pour TOUTES les méthodes
  comparées ; les extraits déjà traités par le LLM (en cache) sont choisis en priorité.
  Les résultats sur sous-corpus et sur corpus complet sont enregistrés séparément (colonne « extraits »).

Appels au LLM (réglé dans .env, limité à 100 requêtes par jour sur Groq), une seule fois grâce aux caches :
  - découpage « agentique » : un appel par extrait long (~70 sur le sous-corpus --extraits 80, ~340 sur tout le corpus) ;
  - recherche « contextuelle_llm » (en option) : un appel par extrait.
La recherche « contextuelle » de l'expérience par défaut n'appelle pas le LLM (en-tête tiré du document).

Ce script ne touche ni à l'index du projet (index/) ni aux passages (processed/).
"""
import argparse
import hashlib
import json
import time

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

import chunkers
import methodes_recherche as mr
from chunkers import DECOUPAGES, clean, decouper
from common import (CORPUS_ID, CORPUS_TEXT, FINQA_DIR, QREL_CID, QREL_QID,
                    QREL_SCORE, QUERY_ID, QUERY_TEXT, RESULTS, ROOT,
                    passage_prefix, pick, query_prefix)

# ---------------------------------------------------------------- ce que l'on compare
MODELES = {
    # nom court    : (nom Hugging Face, pourquoi on le teste)
    "bge-small": ("BAAI/bge-small-en-v1.5", "modèle actuel : petit, entraîné pour la recherche"),
    "bge-base":  ("BAAI/bge-base-en-v1.5", "même famille, 3 fois plus gros : plus précis ?"),
    "e5-small":  ("intfloat/e5-small-v2", "autre famille de même taille, entraînée pour la recherche"),
    "minilm":    ("sentence-transformers/all-MiniLM-L6-v2", "très rapide, modèle généraliste, lit 256 tokens"),
}
MODELE_REF, DECOUPAGE_REF, METHODE_REF = "bge-small", "recursif_300", "semantique"
EXPERIENCES = {
    "decoupage": [(MODELE_REF, d, METHODE_REF) for d in DECOUPAGES],
    "modeles":   [(m, DECOUPAGE_REF, METHODE_REF) for m in MODELES],
    "recherche": [(MODELE_REF, DECOUPAGE_REF, r) for r in mr.METHODES],
    "grille":    [(m, d, METHODE_REF) for m in MODELES for d in DECOUPAGES],
}
KS = [1, 3, 5, 10]
K_CONTEXTE = 5                     # k utilisé dans la chaîne RAG : on mesure la taille du contexte pour ce k
K_FUSION = 50                      # nb de candidats de chaque méthode avant la fusion hybride
CACHE = ROOT / "experiments" / "cache"
SORTIE = RESULTS / "comparaison_embeddings_decoupage.csv"
CLE = ["modele", "decoupage", "methode", "extraits"]

ap = argparse.ArgumentParser()
ap.add_argument("--experience", choices=EXPERIENCES)
ap.add_argument("--modeles", nargs="+", choices=MODELES)
ap.add_argument("--decoupages", nargs="+", choices=DECOUPAGES)
ap.add_argument("--methodes", nargs="+", choices=mr.METHODES + mr.METHODES_OPTION)
ap.add_argument("--n", type=int, default=0, help="nb de questions (0 = toutes)")
ap.add_argument("--extraits", type=int, default=0, help="sous-corpus de N extraits (0 = les 380)")
ap.add_argument("--batch-size", type=int, default=32)
a = ap.parse_args()
if a.experience:
    configs = EXPERIENCES[a.experience]
elif a.modeles or a.decoupages or a.methodes:
    configs = [(m, d, r) for m in (a.modeles or [MODELE_REF]) for d in (a.decoupages or [DECOUPAGE_REF])
               for r in (a.methodes or [METHODE_REF])]
else:
    ap.error("choisir --experience, ou --modeles / --decoupages / --methodes")

# ---------------------------------------------------------------- données FinQA
corpus = pd.read_parquet(FINQA_DIR / "corpus.parquet")
queries = pd.read_parquet(FINQA_DIR / "queries.parquet")
qrels = pd.read_parquet(FINQA_DIR / "qrels.parquet")
cid, ctext = pick(corpus, CORPUS_ID, "id"), pick(corpus, CORPUS_TEXT, "texte")
qid, qtext = pick(queries, QUERY_ID, "id"), pick(queries, QUERY_TEXT, "texte")
r_qid, r_cid = pick(qrels, QREL_QID, "qid"), pick(qrels, QREL_CID, "cid")
if any(c in qrels.columns for c in QREL_SCORE):
    qrels = qrels[qrels[pick(qrels, QREL_SCORE, "score")] > 0]
relevant = qrels.groupby(qrels[r_qid].astype(str))[r_cid].apply(lambda s: set(map(str, s)))
extraits = [(str(i), clean(str(t or "").strip())) for i, t in zip(corpus[cid], corpus[ctext])]

if a.extraits:
    # Sous-corpus : on prend d'abord les extraits déjà traités par le LLM (contextes, découpage agentique),
    # pour ne pas redépenser de requêtes, puis on complète par tirage au sort (toujours le même : graine 42).
    rng = np.random.default_rng(42)
    def priorite(e):
        orig, texte = e
        ctx = mr.contexte_en_cache(texte, decouper(texte, DECOUPAGE_REF))
        return (ctx, chunkers.agentique_en_cache(texte), rng.random())
    extraits = sorted(extraits, key=priorite, reverse=True)[:a.extraits]
    gardes = {o for o, _ in extraits}
    relevant = relevant[relevant.map(lambda ids: bool(ids & gardes))]
    n_ctx = sum(mr.contexte_en_cache(t, decouper(t, DECOUPAGE_REF)) for _, t in extraits)
    n_ag = sum(chunkers.agentique_en_cache(t) for _, t in extraits)
    print(f"Sous-corpus : {len(extraits)} extraits ({n_ctx} contextes et {n_ag} découpages agentiques déjà en cache)")

queries = queries[queries[qid].astype(str).isin(relevant.index)]
if a.n:
    queries = queries.sample(min(a.n, len(queries)), random_state=42)
texte_extrait = dict(extraits)
questions = queries[qtext].tolist()
attendus = [relevant[str(q)] for q in queries[qid]]

CACHE.mkdir(parents=True, exist_ok=True)
_modeles_charges = {}


def charger(nom: str) -> SentenceTransformer:
    """Charge un modèle une seule fois (téléchargé depuis Hugging Face au premier usage)."""
    if nom not in _modeles_charges:
        _modeles_charges[nom] = SentenceTransformer(MODELES[nom][0])
    return _modeles_charges[nom]


def vecteurs(nom_modele: str, textes: list[str], prefixe: str, cle: str) -> tuple[np.ndarray, float]:
    """Vecteurs normalisés des textes, relus depuis le cache s'ils ont déjà été calculés."""
    empreinte = hashlib.sha1(("\n".join(textes) + prefixe).encode()).hexdigest()[:10]
    fichier = CACHE / f"{nom_modele}__{cle}__{empreinte}.npy"
    duree_fichier = fichier.with_suffix(".secondes")
    if fichier.exists():
        duree = float(duree_fichier.read_text()) if duree_fichier.exists() else 0.0
        return np.load(fichier), duree
    t0 = time.time()
    emb = charger(nom_modele).encode([prefixe + t for t in textes], batch_size=a.batch_size,
                                     normalize_embeddings=True, show_progress_bar=True,
                                     convert_to_numpy=True).astype("float32")
    np.save(fichier, emb)
    duree = time.time() - t0
    duree_fichier.write_text(f"{duree:.1f}")
    return emb, duree


def part_tronquee(nom_modele: str, textes: list[str], prefixe: str) -> float:
    """Part des passages plus longs que ce que le modèle sait lire (leur fin est ignorée)."""
    modele = charger(nom_modele)
    limite = modele.max_seq_length
    longueurs = [len(ids) for ids in modele.tokenizer([prefixe + t for t in textes])["input_ids"]]
    return 100 * sum(n > limite for n in longueurs) / len(longueurs)


def decouper_corpus(nom_decoupage: str) -> list[tuple[str, str]]:
    """Découpe les 380 extraits ; chaque passage garde l'identifiant de son extrait d'origine.
    Le résultat du découpage sémantique est mis en cache (il demande des embeddings) ;
    l'agentique a son propre cache, réponse par réponse (experiments/agentique_cache.json)."""
    empreinte = hashlib.sha1("".join(t for _, t in extraits).encode()).hexdigest()[:10]
    fichier = CACHE / f"decoupage__{nom_decoupage}__{empreinte}.json"
    if nom_decoupage == "semantique" and fichier.exists():
        return [tuple(p) for p in json.loads(fichier.read_text(encoding="utf-8"))]
    t0 = time.time()
    chunkers.STATS.update({k: 0 for k in chunkers.STATS})      # compteurs propres à ce découpage
    passages = [(orig, morceau) for orig, texte in extraits for morceau in decouper(texte, nom_decoupage)]
    if nom_decoupage == "semantique":
        fichier.write_text(json.dumps(passages, ensure_ascii=False), encoding="utf-8")
    if nom_decoupage == "agentique":
        st = chunkers.STATS
        print(f"    agentique : {st['agentique_llm']} appel(s) au LLM, {st['agentique_cache']} relu(s) du cache, "
              f"{st['agentique_repli']} repli(s) sur le découpage par structure")
        if st["agentique_repli"] > 0.2 * (st["agentique_llm"] + st["agentique_cache"]):
            print("    ATTENTION : beaucoup de replis. Le LLM est-il bien configuré dans .env (clé Groq) ?"
                  " Relancer : seuls les extraits en repli seront renvoyés au LLM.")
    print(f"    découpage : {len(passages)} passages en {time.time() - t0:.0f} s")
    return passages


def contextualiser(passages: list[tuple[str, str]], avec_llm: bool) -> list[str]:
    """Recherche contextuelle : chaque passage reçoit en tête l'en-tête de son document (sans LLM),
    ou une phrase de contexte écrite par le LLM (contextuelle_llm)."""
    if not avec_llm:
        return [f"{mr.entete(texte_extrait[orig])}\n{morceau}" for orig, morceau in passages]
    mr.STATS.update({k: 0 for k in mr.STATS})
    par_extrait = {}
    for orig, morceau in passages:
        par_extrait.setdefault(orig, []).append(morceau)
    contextes = {}
    for i, (orig, morceaux) in enumerate(par_extrait.items(), 1):
        contextes[orig] = mr.contextes_extrait(texte_extrait[orig], morceaux)
        if i % 25 == 0 or i == len(par_extrait):
            print(f"    contextes : {i}/{len(par_extrait)} extraits traités", flush=True)
    st = mr.STATS
    print(f"    contextes : {st['contexte_llm']} appel(s) au LLM, {st['contexte_cache']} relu(s) du cache, "
          f"{st['contexte_repli']} repli(s) sur l'en-tête de l'extrait")
    if st["contexte_repli"] > 0.2 * len(par_extrait):
        print("    ATTENTION : beaucoup de replis. Le LLM est-il bien configuré dans .env (clé Groq) ?"
              " Relancer : seuls les extraits en repli seront renvoyés au LLM.")
    vus, out = {}, []
    for orig, morceau in passages:
        i = vus.get(orig, 0)
        vus[orig] = i + 1
        out.append(f"{contextes[orig][i]}\n{morceau}")
    return out


def classement(nom_modele: str, textes: list[str], methode: str, cle_cache: str) -> tuple[np.ndarray, float]:
    """Pour chaque question, les indices des passages les mieux classés, selon la méthode de recherche."""
    nom_hf = MODELES[nom_modele][0]
    duree = 0.0

    def dense(k):
        nonlocal duree
        emb, duree = vecteurs(nom_modele, textes, passage_prefix(nom_hf), cle_cache)
        q_emb, _ = vecteurs(nom_modele, questions, query_prefix(nom_hf), "questions")
        index = faiss.IndexFlatIP(emb.shape[1])
        index.add(emb)
        return index.search(q_emb, k)[1]

    def lexical(k):
        return mr.BM25(textes).search(questions, k)

    if methode in ("semantique", "contextuelle", "contextuelle_llm"):
        return dense(max(KS)), duree
    if methode == "lexicale":
        return lexical(max(KS)), 0.0
    # hybride : on fusionne les 50 premiers de chaque méthode
    return mr.rrf([dense(K_FUSION), lexical(K_FUSION)], max(KS)), duree


def evaluer(nom_modele: str, nom_decoupage: str, methode: str) -> dict:
    # 1. découpage : chaque passage garde l'identifiant de son extrait d'origine
    passages = decouper_corpus(nom_decoupage)
    origines = np.array([o for o, _ in passages])
    textes = [t for _, t in passages]
    cle_cache = nom_decoupage
    if methode.startswith("contextuelle"):
        avec_llm = methode == "contextuelle_llm"
        textes = contextualiser(passages, avec_llm)
        cle_cache = f"{nom_decoupage}_{'contexte_llm' if avec_llm else 'entete'}"

    # 2. recherche : les 10 premiers passages pour chaque question
    I, duree = classement(nom_modele, textes, methode, cle_cache)

    # 3. pour chaque question : à quel rang arrive le premier passage du bon extrait ?
    rangs, mots_contexte = [], []
    for ligne, attendu in zip(I, attendus):
        trouves = origines[ligne]
        rang = next((r + 1 for r, o in enumerate(trouves) if o in attendu), None)
        rangs.append(rang)
        mots_contexte.append(sum(len(textes[i].split()) for i in ligne[:K_CONTEXTE]))

    n = len(rangs)
    nom_hf = MODELES[nom_modele][0]
    ligne = {
        "modele": "aucun (BM25)" if methode == "lexicale" else nom_modele,
        "decoupage": nom_decoupage, "methode": methode, "extraits": len(extraits), "questions": n,
        "passages": len(textes),
        "mots_par_passage": round(float(np.mean([len(t.split()) for t in textes]))),
        "passages_tronques_%": 0.0 if methode == "lexicale"
        else round(part_tronquee(nom_modele, textes, passage_prefix(nom_hf)), 1),
    }
    for k in KS:
        ligne[f"recall@{k}_%"] = round(100 * sum(r is not None and r <= k for r in rangs) / n, 1)
    ligne["mrr@10"] = round(sum(1 / r for r in rangs if r) / n, 3)
    ligne[f"mots_contexte_k{K_CONTEXTE}"] = round(float(np.mean(mots_contexte)))
    ligne["temps_calcul_s"] = round(duree)   # temps de calcul des vecteurs des passages (relu du cache si déjà fait)
    if nom_decoupage == "agentique":
        ligne["replis_llm"] = chunkers.STATS["agentique_repli"]
    if methode == "contextuelle_llm":
        ligne["replis_llm"] = mr.STATS["contexte_repli"]
    return ligne


# ---------------------------------------------------------------- exécution
def enregistrer(lignes: list[dict]) -> None:
    """Ajoute les résultats au fichier CSV (une configuration déjà présente est remplacée)."""
    nouveau = pd.DataFrame(lignes)
    RESULTS.mkdir(exist_ok=True)
    if SORTIE.exists():
        ancien = pd.read_csv(SORTIE, sep=";", encoding="utf-8-sig")
        if "methode" not in ancien.columns:
            ancien["methode"] = METHODE_REF
        if "extraits" not in ancien.columns:
            ancien["extraits"] = 380
        deja = set(map(tuple, nouveau[CLE].values))
        ancien = ancien[[tuple(x) not in deja for x in ancien[CLE].values]]
        nouveau = pd.concat([ancien, nouveau], ignore_index=True)
    nouveau.to_csv(SORTIE, index=False, sep=";", encoding="utf-8-sig")


print(f"{len(configs)} configuration(s) sur {len(questions)} questions FinQA et {len(extraits)} extraits\n")
lignes = []
for m, d, r in configs:
    print(f"--- modèle {m} + découpage {d} + recherche {r}", flush=True)
    resultat = evaluer(m, d, r)
    lignes.append(resultat)
    print(f"    recall@3 = {resultat['recall@3_%']} %, recall@5 = {resultat['recall@5_%']} %, "
          f"passages tronqués = {resultat['passages_tronques_%']} %, calcul = {resultat['temps_calcul_s']} s")
    if resultat.get("replis_llm"):
        print(f"    (dont {resultat['replis_llm']} repli(s) faute de réponse du LLM : résultat à refaire plus tard)")
    if not a.n:
        enregistrer([resultat])                          # enregistré tout de suite : rien n'est perdu en cas d'arrêt
    print()

tableau = pd.DataFrame(lignes)
colonnes = CLE + ["passages", "mots_par_passage", "passages_tronques_%",
                  "recall@1_%", "recall@3_%", "recall@5_%", "recall@10_%", "mrr@10",
                  f"mots_contexte_k{K_CONTEXTE}", "temps_calcul_s"]
colonnes += [c for c in ["replis_llm"] if c in tableau.columns]
print(tableau[colonnes].sort_values("recall@5_%", ascending=False).to_string(index=False))
print(f"\nRésultats enregistrés : {SORTIE}" if not a.n else "\n(test sur un échantillon : résultats non enregistrés)")
