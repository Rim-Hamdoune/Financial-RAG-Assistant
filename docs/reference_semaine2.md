# RAG vectoriel de référence (semaine 2)

Version figée du système vectoriel, conservée pour la comparaison finale de la semaine 4.
Étiquette Git : **`v-semaine2`** (pour la retrouver : `git checkout v-semaine2`).

## Paramètres

| Élément | Valeur |
|---|---|
| Corpus | FinQA (1 427 passages) + FinanceBench (32 620 passages), index commun de 34 047 passages |
| Découpage FinQA | par structure, 300 mots maximum, tableau gardé entier avec sa légende (`chunkers.chunk_structure`) |
| Découpage FinanceBench | fenêtres de 250 mots, chevauchement de 40 (`src/chunking.py`) |
| Modèle d'embedding | `BAAI/bge-small-en-v1.5` (384 dimensions, vecteurs normalisés) |
| Préfixe des questions | `Represent this sentence for searching relevant passages: ` |
| Index | FAISS `IndexFlatIP` (similarité cosinus, recherche exacte) |
| Méthode de recherche | sémantique (vectorielle seule) |
| Nombre de passages k | 5 |
| LLM | Groq `openai/gpt-oss-20b`, température 0, 800 jetons max., effort de raisonnement `low` |
| Prompt | version `v3` (`src/generation/prompt.py`) |
| Vérification des citations | `citations.py` (identifiants cités, inventés, non cités) |

## Lancement

```powershell
# 1. Environnement
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements_generation.txt

# 2. Clé Groq : copier .env.example en .env et y mettre GROQ_API_KEY (ne jamais pousser .env)

# 3. Données et index (une seule fois ; l'index prend environ 2 h 30 sur CPU sans cache)
python 02_prepare_finqa.py
python 03_build_index.py

# 4. Poser une question
python rag.py -q "What was 3M's capital expenditure in FY2018?"
python rag.py -q "..." --corpus financebench -k 5
```

Chaque réponse est enregistrée dans `results/rag_runs.jsonl`.

## Résultats de référence

- FinQA seul, k = 5 : Recall@5 = 70,9 %. Index commun, k = 5 : 55,5 %.
- FinanceBench, recherche sémantique : bonne page dans le top 5 = 34,7 %, bon rapport = 82,7 %.
