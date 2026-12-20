# Semaine 3 - Personne A : graphe de connaissances + prompts de la variante

Version corrigée après les retours de B (voir `retours_semaine3_personne_A.pdf`).

## Ce qui a changé par rapport à la première version
1. **Format commun** : `src/graph/export_graphe.py` (nouveau) convertit le graphe au format de `graphe.py`
   (`docs/format_graphe.md`). `build_graph` l'appelle à la fin : il écrit `data/graph/kg.json` ET `graph/graphe.json`,
   le fichier lu par la recherche de B.
2. **Métadonnées FinanceBench** : entreprise, année et type de chaque rapport sont lus dans
   `financebench_document_information.jsonl` (84 rapports reconnus au lieu de 78, dont les 8-K).
   Le nom d'un noeud Rapport est le `doc_id` des passages (`3M_2018_10K`). `COMPANY_ALIASES` couvre les 32 entreprises.
3. **Indicateurs cités sans valeur** : chaque passage qui cite un indicateur crée une relation DECLARE (sans valeur),
   en plus des relations DECLARE avec valeur et année.
4. **Valeurs parasites filtrées** : les nombres de 1 ou 2 chiffres (renvois de notes, numéros de page) sont ignorés.
5. `verifier echantillon` tire en priorité les relations DECLARE avec valeur.

Mesure avec la recherche de B (150 questions FinanceBench) : bon rapport 96,7 %, bonne page parmi les passages 36,0 %
(première version : 70,0 % et 10,7 % ; graphe d'essai de B : 96,7 % et 32,0 %).

## Installation
D'abord récupérer main (`git pull`) : `graphe.py`, `recherche_graphe.py` et `docs/format_graphe.md` doivent être présents.

    pip install networkx pandas pyarrow

Copier `src/graph/` et `src/generation/variante.py` dans le dépôt, et `tests/test_smoke.py` dans `tests/`.

## Ordre de travail
1. Test sans données :  `python tests/test_smoke.py` -> "OK (partie A)" puis "format commun OK"
2. Graphe complet :     `python -m src.graph.build_graph` -> data/graph/kg.json, graph/graphe.json,
   results/graph_stats.json ("problèmes de format : 0")
3. Contrôle avec B :    `python recherche_graphe.py --eval` -> 96,7 % bon rapport, 36,0 % bonne page
4. Vérification :       `python -m src.graph.verifier echantillon --n 30`, remplir la colonne `correct` (1/0)
   dans results/graph_verification.csv, puis `python -m src.graph.verifier taux`
5. Publier sur une branche :

       git checkout -b semaine3-A
       git add src/graph src/generation/variante.py tests/test_smoke.py graph/graphe.json results/graph_stats.json results/graph_verification.csv README_A_semaine3.md
       git commit -m "Graphe de connaissances (format commun) et prompts de la variante"
       git push -u origin semaine3-A

## Format du fichier lu par B (graph/graphe.json)
Voir `docs/format_graphe.md`. Noeuds : entreprise, rapport (nom = doc_id, attributs annee, type_doc, entreprise),
section, indicateur, annee. Relations : PUBLIE, CONTIENT, DECLARE (avec ou sans valeur/annee), CONCERNE ;
chaque relation porte ses `passage_ids`.

## Variante corrective (quota Groq : 100 requêtes/jour)
- `juger(question, passages, mode="hybride")` : contrôle gratuit (année/société absentes), LLM seulement si besoin.
- `reformuler(question, raison, use_llm=True)` : repli automatique sans LLM si erreur/quota.
- B branche ces deux fonctions dans sa boucle (`variante_corrective.py`).
- Test réel à faire avec Groq (le mock ne renvoie pas de JSON) : 5 à 10 appels suffisent.

## Trame de l'état d'avancement (partie A, à compléter)
- Périmètre : 32 entreprises, 84 rapports, __ entités, __ relations (results/graph_stats.json)
- Outils : NetworkX ; GraphRAG écarté (un appel LLM par passage vs 100 requêtes/jour)
- Extraction : métadonnées FinanceBench + mentions d'indicateurs + valeurs (indicateur, année, valeur) sans LLM ; harmonisation des noms
- Vérification manuelle : 30 relations, taux d'erreur __ %
- Difficultés : passages sans retours à la ligne (tableaux aplatis), année de colonne, noms de sociétés, valeurs parasites
- Prompts : juger (verdict + raison), reformuler ; résultats des tests __
