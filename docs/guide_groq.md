# Guide - Personne A, semaine 2 : LLM avec Groq

## 0. Attention : les modeles Llama de Groq ont ete retires
`llama-3.1-8b-instant` et `llama-3.3-70b-versatile` sont arretes sur Groq depuis le 16/08/2026 (comptes gratuits).
Groq recommande `openai/gpt-oss-20b` (remplacant du 8B) et `openai/gpt-oss-120b` (remplacant du 70B).
Le code utilise `openai/gpt-oss-20b` par defaut ; le nom se change dans `.env` (LLM_MODEL).
Pour un vrai Llama : Ollama en local (`llama3.2:3b`), voir section 9.

## 1. Branche Git
    git switch main
    git pull origin main
    git switch -c feature/llm-generation

## 2. Compte et cle API
1. Creer un compte sur https://console.groq.com
2. Menu "API Keys" -> "Create API Key" -> copier la cle (commence par `gsk_`). Elle n'est affichee qu'une fois.
3. Regarder la page "Limits" du compte : requetes/minute, requetes/jour, tokens/minute pour votre modele.

## 3. Fichier .env (jamais commite)
    copy .env.example .env
Ouvrir `.env` et coller la cle apres `GROQ_API_KEY=`. Verifier que `.env` est dans `.gitignore` (c'est le cas).

## 4. Installation
    pip install -r requirements_generation.txt

## 5. Copier les fichiers du pack dans le repo
`src/generation/`, `notebooks/05_llm_connection.ipynb`, `notebooks/06_prompt_tests.ipynb`,
`data/generation/manual_cases.json`, `.env.example`, `requirements_generation.txt`, `docs/`.
Il faut que `data/processed/financebench_passages.parquet` et `results/financebench_tests.csv` existent (semaine 1).

## 6. Notebook 05 : connexion et choix du modele
1. Verifier que la cle est detectee.
2. Lister les modeles (`llm_client.list_models()`) et choisir dans cette liste.
3. Test "hello", puis comparer 2 candidats sur un meme cas (temps, citations, abstention).
4. Noter le choix, `temperature=0`, `max_tokens` et la raison.

## 7. Notebook 06 : prompt
1. Le banc d'essai contient pour chaque test FinanceBench : passages attendus seuls ("clean"),
   passages attendus + 2 distracteurs ("noisy"), et 4 pieges (mauvaise annee, retrieval rate, hors sujet, information future).
2. Lancer v1 (naif), v2 (consignes strictes), v3 (verification annee/societe, tableaux, exemple).
3. Lire le tableau de synthese et les reponses fausses, corriger le prompt dans `src/generation/prompt.py`, relancer.
4. Remplir `manual_correct` dans `results/prompt_tests.csv` (1/0).
5. Mettre la meilleure version dans `.env` : `PROMPT_VERSION=v3`.
Pour atteindre 12 cas ou plus, ajouter des cas dans `data/generation/manual_cases.json` :

    [{"id": "FQ1", "category": "finqa", "question": "...", "passage_ids": ["finqa::000000025::c0"],
      "expected_behavior": "answer", "expected_contains": ["2.5"], "gold_ids": ["finqa::000000025::c0"]}]

(`passage_ids` : identifiants pris dans les fichiers `data/processed/*passages*.parquet`.)

## 8. Contrat avec la personne B
    generate(question, passages) -> {"answer": "...", "cited_ids": ["..."]}
- `passages` : liste de dicts (sortie de `retrieve`) avec passage_id, text, doc_id, page/position, source, corpus, score.
- `cited_ids` contient TOUS les ids cites, meme inventes : B verifie qu'ils font partie des passages transmis.
- Abstention : phrase exacte "I cannot answer this from the provided passages.", `cited_ids = []`, `abstained = True`.
- Champs en plus : `abstained`, `meta` (modele, version du prompt, latence).
- Sans cle ni reseau : `LLM_PROVIDER=mock` donne un faux LLM pour tester l'assemblage `rag.py`.

## 9. Variante locale avec Ollama (Llama 3.2 3B)
Installer Ollama, puis `ollama pull llama3.2:3b` (ou `qwen2.5:3b`), `pip install ollama`, et dans `.env` :
    LLM_PROVIDER=ollama
    LLM_MODEL=llama3.2:3b
Sur CPU, compter plusieurs secondes a une minute par reponse (a mesurer). `OLLAMA_NUM_CTX=8192` evite la troncature du prompt.

## 10. Depannage
| Message | Cause | Action |
|---|---|---|
| GROQ_API_KEY manquante | `.env` absent ou mal place | `.env` a la racine du repo ; redemarrer le noyau du notebook |
| 401 / invalid api key | cle fausse ou revoquee | regenerer la cle |
| Modele arrete / introuvable | nom retire | `list_models()` puis `LLM_MODEL` dans `.env` |
| 429 | limite de requetes ou de tokens | le code reessaie ; augmenter `LLM_PAUSE_S`, reduire k ou la taille des passages |
| Reponse vide | le raisonnement interne consomme `max_tokens` | le code double automatiquement ; sinon `LLM_MAX_TOKENS=1500` ou `LLM_REASONING_EFFORT=low` |

## 11. A rediger (etat d'avancement, 2 pages)
Voir `docs/etat_avancement_A_semaine2.md`.
