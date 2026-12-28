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

- **Découpage FinQA** : découpage basé sur la structure (`chunk_structure` dans `chunkers.py`) : phrases entières,
  chaque tableau gardé entier avec sa légende, 300 mots au plus (limite du modèle : 512 tokens). C'est le meilleur
  des découpages comparés par `06_compare.py` (recall@5 de 70,9 % contre 63,8 % pour les fenêtres de 300 mots du
  départ, avec 40 % de texte en moins envoyé au LLM).
- **Découpage FinanceBench** : fenêtres de 250 mots (chevauchement de 40), page par page, pour que chaque passage
  cite une page exacte. Chaque corpus a ainsi le découpage qui lui convient ; le format commun des passages le permet.
- **Modèle** : `BAAI/bge-small-en-v1.5` pour les deux corpus. Il est en anglais comme les corpus, léger
  (384 dimensions) et rapide sur CPU ; il utilise une instruction devant les questions, gérée dans `common.py`.
  `06_compare.py` a comparé 4 modèles sur FinQA : `intfloat/e5-small-v2` y fait mieux (recall@5 de 72,4 % contre
  65,3 %), mais l'adopter obligerait à recalculer les 32 620 vecteurs FinanceBench (environ 3 h 15 sur CPU) ;
  `bge-base` n'apporte que 2,5 points pour un calcul 3 fois plus long. C'est une piste d'amélioration.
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
| `contextuelle` | En-tête tiré du document (30 premiers mots de l'extrait : entreprise, section) ajouté à chaque passage, puis recherche sémantique. Sans LLM (*contextual chunk headers*) |
| `contextuelle_hybride` | Passages avec en-tête + recherche hybride |
| `contextuelle_llm` (option) | Version originale : une phrase de contexte écrite par le LLM pour chaque passage. Sur sous-corpus : `--methodes contextuelle_llm --extraits 80` |

| Commande | Ce qui est comparé | Durée sur CPU (environ) |
|---|---|---|
| `python 06_compare.py --experience decoupage` | 4 découpages (l'agentique appelle le LLM) | 25 min, + LLM |
| `python 06_compare.py --experience modeles` | 4 modèles | 30 min |
| `python 06_compare.py --experience recherche` | 5 méthodes de recherche (sans LLM) | 10 min |
| `python 06_compare.py --experience grille` | 4 modèles × 4 découpages | plusieurs heures |
| ajouter `--n 100` | test rapide sur 100 questions, sans enregistrer | quelques minutes |
| ajouter `--extraits 80` | sous-corpus de 80 extraits et leurs questions, pour toutes les méthodes comparées | quelques minutes, + appels au LLM |

**Limite de l'API gratuite** : Groq autorise 100 requêtes par jour pour `openai/gpt-oss-20b`. Seul le découpage
agentique appelle le LLM dans les expériences par défaut (environ une requête par extrait long) : il est donc comparé sur
un sous-corpus (`--extraits 80`, environ 70 requêtes), en priorité sur les extraits déjà traités par le LLM. Toutes les
méthodes comparées sont mesurées sur ce même sous-corpus ; ses résultats sont enregistrés à part (colonne `extraits`)
et ne se comparent pas à ceux du corpus complet.

Résultats : `results/comparaison_embeddings_decoupage.csv` (recall@1/3/5/10, MRR@10, nombre et taille des passages,
part des passages tronqués, taille du contexte pour k = 5, temps de calcul). Les calculs et les réponses du LLM sont
mis en cache dans `experiments/` (non versionné) : rien n'est calculé ni demandé deux fois.

## Méthodes de recherche sur FinanceBench

`07_eval_financebench.py` compare les recherches sémantique, lexicale (BM25) et hybride sur les 150 questions
FinanceBench, avec les vecteurs déjà présents dans l'index commun (rien n'est recalculé, quelques minutes).
Un succès « bonne page » = un des k premiers passages est sur une page de preuve du bon rapport ; « bon rapport » =
un des k premiers passages vient du bon rapport. La recherche contextuelle n'y est pas testée (2 h 30 de calcul,
et elle était la moins bonne sur FinQA).

```bash
python 07_eval_financebench.py
```

Résultats : `results/comparaison_financebench.csv` (résumé) et `results/financebench_recherche_detail.csv` (par question).

## Semaine 3 : graphe de connaissances, récupération hybride, variante corrective, interface

### RAG vectoriel de référence

La version de la semaine 2 est figée par l'étiquette Git `v-semaine2` ; ses paramètres et son lancement sont
décrits dans `docs/reference_semaine2.md`. Pour la retrouver : `git checkout v-semaine2` (retour : `git checkout main`).

### Dépendances et configuration

```bash
pip install -r requirements.txt              # + networkx, streamlit
pip install -r requirements_generation.txt   # client Groq
```

Fichier `.env` (copié depuis `.env.example`, jamais publié) : `GROQ_API_KEY`, `LLM_PROVIDER=groq`,
`LLM_MODEL=openai/gpt-oss-20b`, `PROMPT_VERSION=v3`. Pour tester sans consommer le quota :
`$env:LLM_PROVIDER="mock"` (PowerShell) ou `export LLM_PROVIDER=mock`.
L'index FAISS de la semaine 2 (`03_build_index.py`) est nécessaire pour la récupération et l'interface.

### Lancement

| Étape | Commande | Ce que ça fait |
|---|---|---|
| 1. Graphe (A) | `python -m src.graph.build_graph` | Construit le graphe sans LLM → `graph/graphe.json` (format commun) |
| 2. Vérification (A) | `python -m src.graph.verifier echantillon --n 30` puis `taux` | 30 relations à vérifier à la main → taux d'erreur |
| 3. Recherche graphe (B) | `python recherche_graphe.py -q "..."` / `--eval` | Entités, rapports, relations et passages ; évaluation sur 150 questions |
| 4. Hybride (B) | `python recherche_hybride.py -q "..."` / `--eval` | Vectoriel vs hybride (RRF et filtre) → `results/hybride_financebench.csv` |
| 5. Chaîne (B) | `python rag_hybride.py -q "..." --config vectoriel\|hybride\|hybride_variante` | Réponse, sources, relations, décisions de la variante ; `--toutes` pour les 3 |
| 6. Test du juge (A) | `python tests/test_juge.py` | 12 jugements sur des passages connus (environ 9 requêtes) |
| 7. Tests (B) | `python tests_semaine3.py` | 9 questions × 3 configurations → `results/tests_semaine3.md` et `.csv` (environ 35 requêtes) |
| 8. Interface (B) | `streamlit run app.py` | http://localhost:8501 : question, choix de la configuration, réponse, sources, relations |

Chaque question passée par `rag_hybride.py`, l'interface ou les tests est enregistrée dans
`results/traces/traces.jsonl` : configuration, entités et relations, passages retenus, décisions de la variante,
réponse, vérification des citations, temps de chaque étape.

### Fichiers

| Fichier | Responsable | Rôle |
|---|---|---|
| `graphe.py`, `docs/format_graphe.md` | B | Format commun du graphe (contrat A/B), chargement, vérification |
| `src/graph/` | A | Construction du graphe : métadonnées, sections, indicateurs, valeurs, export |
| `graphe_essai.py` | B | Graphe d'essai sans valeurs (utilisé si `graph/graphe.json` est absent) |
| `recherche_graphe.py` | B | Recherche dans le graphe (profondeur 2 au plus) |
| `recherche_hybride.py` | B | Fusion vecteur + graphe (mode « filtre » retenu, RRF, 5 passages, 1 600 mots) |
| `src/generation/variante.py` | A | Juge (contrôle sans LLM puis LLM, JSON) et reformulation |
| `variante_corrective.py` | B | Boucle corrective : 2 corrections au plus, puis réponse ou « information insuffisante » |
| `rag_hybride.py`, `app.py` | B | Chaîne à 3 configurations et interface Streamlit |
| `questions_test.json`, `tests_semaine3.py` | B | Questions et série de tests des 3 configurations |

### Résultats principaux

- Hybride (mode filtre) sur 150 questions FinanceBench : bonne page dans le top 5 = 49,3 % (vectoriel : 34,7 %),
  bon rapport = 94,7 % (vectoriel : 82,7 %).
- Graphe : 932 nœuds, 7 576 relations ; vérification manuelle : relations utilisées par la recherche justes à 90 %,
  valeurs extraites par règles peu fiables (2 sur 20).
- Tests (9 questions × 3 configurations) : comportement attendu 5/9 (vectoriel), 6/9 (hybride), 5/9 (hybride + variante) ;
  aucune citation inventée ; tous les pièges refusés.

## Semaine 4 : évaluation, analyse et stabilisation

### Lancer le projet depuis un clone neuf

```powershell
git clone https://github.com/Rim-Hamdoune/Financial-RAG-Assistant.git
cd Financial-RAG-Assistant
python -m venv .venv
.venv\Scripts\activate                      # Linux / macOS : source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements_generation.txt
copy .env.example .env                      # puis écrire sa clé GROQ_API_KEY dans .env (jamais publié)
```

**Index FAISS** (`index/`, plusieurs dizaines de Mo, non versionné) : deux possibilités.

- Le récupérer auprès de l'équipe (archive `index.zip` partagée par Drive) et le décompresser à la racine du projet,
  pour obtenir `index/` ;
- ou le **reconstruire** : `python 03_build_index.py` (indexe `processed/finqa_passages.parquet` et
  `data/processed/financebench_passages.parquet`, 34 047 passages ; environ 2 h 30 sur CPU la première fois,
  reprend où il s'est arrêté).

Les passages (`processed/`, `data/processed/`) et le graphe (`graph/graphe.json`) sont versionnés. Pour reconstruire
le graphe : voir [`docs/reconstruction_graphe.md`](docs/reconstruction_graphe.md).

**Vérifications rapides** :

```powershell
$env:LLM_PROVIDER="mock"                                   # sans consommer le quota Groq
python tests/test_smoke.py                                 # graphe et juge
python rag_hybride.py -q "What is the FY2018 capital expenditure amount for 3M?" --toutes
Remove-Item Env:LLM_PROVIDER                               # retour à Groq
python rag_hybride.py -q "What is the FY2018 capital expenditure amount for 3M?" --config hybride
streamlit run app.py                                       # http://localhost:8501
```

### Évaluation des trois configurations

Version évaluée : étiquette Git `v-evaluation`. Paramètres complets : [`docs/parametres_configurations.md`](docs/parametres_configurations.md).

| Étape | Commande | Ce que ça produit |
|---|---|---|
| 1. Vérifier un jeu de questions | `python evaluation_semaine4.py --verifier evaluation/questions_A.json` | Champs, catégories, identifiants de passages, documents et pages (0 requête) |
| 2. Exécuter | `python evaluation_semaine4.py --questions evaluation/questions_A.json` | `results/evaluation/resultats_A.csv` (une ligne par question et configuration) et `evaluation/annotations_A.csv` à compléter ; reprend où il s'est arrêté (`--reset` pour tout relancer, `--pause 6` entre deux cas) |
| 3. Annoter | ouvrir `evaluation/annotations_X.csv` | pertinence de chaque passage (0/1/2), fidélité, exactitude, sources (0/1/2), justification |
| 4. Mesurer | `python evaluation_semaine4.py --metriques` | `results/evaluation/metriques.csv` et `tableau_comparatif.md` : par configuration, par catégorie, apport du graphe, apport de la variante, détail par question (0 requête) |

| Fichier | Contenu |
|---|---|
| `evaluation/questions_A.json`, `questions_B.json` | 20 questions annotées (8 factuelles, 6 multi-informations, 6 sans réponse) : éléments attendus, passages justificatifs, documents, pages |
| `evaluation/annotations_A.csv`, `annotations_B.csv` | 60 jugements (20 questions × 3 configurations) |
| `results/evaluation/resultats_A.csv`, `resultats_B.csv` | réponses, passages transmis, citations, requêtes, temps |
| `results/evaluation/tableau_comparatif.md` | tableau comparatif final |
| `docs/etat_avancement_A.md`, `docs/etat_avancement_B.md` | analyses de chaque personne |

Coût : environ 5 requêtes Groq par question pour les 3 configurations (quota gratuit : 100 par jour et
10 par minute).

### Résultats principaux (20 questions, 60 cas)

| Configuration | nDCG@5 | Exactitude (0-2) | Refus corrects | Requêtes | Temps moyen |
|---|---|---|---|---|---|
| vectoriel | 0,58 | 1,40 | 6/6 | 20 | 8,0 s |
| hybride | 0,72 | 1,40 | 6/6 | 20 | 4,2 s |
| hybride + variante | 0,72 | 1,50 | 6/6 | 52 | 23,2 s |

Le graphe améliore le classement des passages sur FinanceBench sans changer les réponses ; la variante rattrape une
question multi-informations pour 2,6 fois plus de requêtes. Configuration conseillée par défaut : `hybride`.
