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
