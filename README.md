# Financial-RAG-Assistant

Projet RAG – Semaine 1. Partie B : FinQA, indexation et recherche.
## Installation

```bash
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

Placer ces scripts à la racine du projet, à côté du dossier `data/` :

```
projet/
├── data/
│   ├── financebench/...
│   └── finqa_retrieval/{corpus,queries,qrels}.parquet
├── common.py
├── 01_explore_finqa.py ... 04_eval_finqa.py, search.py
```

## Ordre de lancement

| Étape | Commande | Ce que ça produit |
|---|---|---|
| 1. Explorer | `python 01_explore_finqa.py` | Structure, tailles, contrôle qualité (pour l'inventaire) |
| 2. Préparer | `python 02_prepare_finqa.py` | `processed/finqa_passages.parquet` |
| 3. Indexer | `python 03_build_index.py` | `index/` (FAISS + passages + config), rechargement vérifié |
| 4. Chercher | `python search.py -q "ta question"` | Top 3 avec sources |
| 5. Évaluer | `python 04_eval_finqa.py` | Recall@1/3/10, MRR + `processed/finqa_tests.csv` |

Le premier lancement de l'étape 3 télécharge le modèle (~130 Mo pour bge-small).
Sur CPU, compter quelques minutes selon la taille du corpus.

## Format commun des passages

Un fichier parquet par corpus dans `processed/`, avec au minimum :

| Colonne | Contenu | Exemple FinanceBench |
|---|---|---|
| `passage_id` | Identifiant unique | `financebench::3M_2018_10K::p12::c3` |
| `text` | Texte du passage | ... |
| `doc_id` | Document source | `3M_2018_10K` |
| `position` | Repère pour le retrouver | `page 12` |
| `source` | Origine / URL | URL ou nom du PDF |
| `corpus` | `finqa` ou `financebench` | `financebench` |

Ensuite, un seul index pour les deux corpus :

```bash
python 03_build_index.py --passages processed/finqa_passages.parquet processed/financebench_passages.parquet
python search.py -q "..." --corpus financebench
```

## Choix techniques

- **Découpage FinQA** : on garde les passages d'origine (déjà découpés et jugés par les qrels).
  Seuls ceux de plus de 300 mots sont redécoupés en fenêtres de 300 mots avec 50 de chevauchement,
  sinon le modèle (limite de 512 tokens) en tronquerait la fin.
- **Modèle** : `BAAI/bge-small-en-v1.5`, car le corpus est en anglais. Il est léger (384 dimensions)
  et bien classé sur les benchmarks de recherche. Il utilise une instruction devant les questions,
  gérée dans `common.py`. Variante plus précise : `BAAI/bge-base-en-v1.5` (option `--model`).
- **Index** : FAISS `IndexFlatIP` sur vecteurs normalisés, soit une similarité cosinus en recherche exacte.
  Pas besoin d'index approximatif à cette échelle ; sauvegarde et rechargement en une ligne.
- **Lien vecteur ↔ texte** : la ligne *i* de `passages.parquet` correspond au vecteur *i* de l'index.
  Le script 3 vérifie cet alignement après rechargement.

## Semaine 2 : chaîne RAG (question → passages → réponse avec sources)

### Lancement

| Étape | Commande | Ce que ça fait |
|---|---|---|
| 1. Index commun | `python 03_build_index.py` | Indexe FinQA + FinanceBench (~33 700 passages, environ 2 h 30 sur CPU la première fois). Reprend où il s'est arrêté en cas d'interruption. |
| 2. Choisir k | `python 05_choose_k.py` | Taux de bon passage transmis et longueur du contexte pour k = 1, 3, 5, 8, 10 → `results/choix_k_finqa.csv` |
| 3. Récupération seule | `python retrieval.py "ta question" -k 5` | Les k passages avec leur référence (document, page, section) |
| 4. Chaîne complète | `python rag.py` | Mode interactif : question → réponse, sources citées, passages consultables |
| | `python rag.py -q "ta question" --corpus financebench` | Une seule question, limitée à un corpus |

Chaque question posée à `rag.py` est enregistrée dans `results/rag_runs.jsonl` (passages, réponse, citations),
pour remplir le tableau des tests.

### Lien entre les deux parties

| Fonction | Fichier | Responsable | Entrée → sortie |
|---|---|---|---|
| `retrieve(question, k, corpus=None)` | `retrieval.py` | B | question → liste de passages (`rank`, `passage_id`, `text`, `doc_id`, `corpus`, `page`, `section`, `position`, `source`, `reference`, `score`) |
| `generate(question, passages)` | `src/generation/generate.py` | A | question + passages → `{"answer": ..., "cited_ids": [...], "abstained": bool, "meta": {...}}` |

- `page` est la page imprimée du rapport (FinanceBench) ; elle est reprise dans l'en-tête du passage envoyé au LLM.
- Le LLM cite les passages par leur `passage_id` entre crochets (ex. `[FB_000123]`). `cited_ids` contient tous les
  identifiants cités, même inventés : `citations.py` vérifie qu'ils font partie des passages transmis et signale les autres.
- `abstained` vaut `True` quand le modèle répond « I cannot answer this from the provided passages. » ;
  l'absence de citation est alors normale.
- Tant que `src/generation/generate.py` n'est pas présent, `rag.py` utilise une réponse factice, clairement signalée.
  Si le module est présent mais qu'une de ses bibliothèques manque, `rag.py` affiche l'erreur au lieu de la cacher.

## Comparaison : modèles d'embeddings, découpages, méthodes de recherche

`06_compare.py` compare, sur FinQA (le corpus dont on connaît les bonnes réponses), trois choses,
une à la fois (le reste fixé sur la référence : bge-small, découpage récursif, recherche sémantique).

**Découpages** (`chunkers.py`)

| Découpage | Méthode |
|---|---|
| `recursif_300` | Récursif : séparateurs du plus fort au plus faible (saut de ligne, fin de phrase, ligne de tableau, espace) |
| `structure_300` | Basé sur la structure : phrases entières, chaque tableau gardé entier avec sa légende |
| `semantique` | Sémantique : coupe là où le sens change entre deux phrases voisines (embeddings) |
| `agentique` | Agentique : le LLM choisit les coupures et donne un titre à chaque passage |

**Modèles d'embeddings** : `bge-small` (actuel), `bge-base`, `e5-small`, `minilm`.

**Méthodes de recherche** (`methodes_recherche.py`)

| Recherche | Méthode |
|---|---|
| `semantique` | Dense : vecteurs + similarité cosinus (méthode actuelle) |
| `lexicale` | BM25 : mots exacts en commun, les mots rares comptant davantage |
| `hybride` | Sémantique + lexicale, classements fusionnés (Reciprocal Rank Fusion) |
| `contextuelle` | Une phrase de contexte écrite par le LLM ajoutée à chaque passage, puis recherche sémantique |
| `contextuelle_hybride` | Passages contextualisés + recherche hybride |

| Commande | Ce qui est comparé | Durée sur CPU (environ) |
|---|---|---|
| `python 06_compare.py --experience decoupage` | 4 découpages | 25 min, + 30 à 60 min de LLM la 1re fois |
| `python 06_compare.py --experience modeles` | 4 modèles | 30 min |
| `python 06_compare.py --experience recherche` | 5 méthodes de recherche | 10 min, + 30 à 60 min de LLM la 1re fois |
| `python 06_compare.py --experience grille` | 4 modèles × 4 découpages | plusieurs heures |
| ajouter `--n 100` | test rapide sur 100 questions, sans enregistrer | quelques minutes |

Résultats : `results/comparaison_embeddings_decoupage.csv` (recall@1/3/5/10, MRR@10, nombre et taille des passages,
part des passages tronqués, taille du contexte pour k = 5, temps de calcul). Les calculs et les réponses du LLM sont
mis en cache dans `experiments/` (non versionné) : rien n'est calculé ni demandé deux fois.
