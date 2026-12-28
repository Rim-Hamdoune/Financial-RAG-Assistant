# Paramètres des trois configurations (version évaluée : étiquette `v-evaluation`)

Les trois configurations utilisent **le même corpus, le même index, le même LLM et le même prompt**. Seule la
récupération change (et, pour la variante, le contrôle des passages). Les valeurs ci-dessous sont celles du code de
l'étiquette `v-evaluation`, avec laquelle les 60 cas de la semaine 4 ont été exécutés.

## Paramètres communs

| Élément | Valeur | Où |
|---|---|---|
| Corpus | 34 047 passages : 32 620 FinanceBench (`FB_000001`…) et 1 427 FinQA (`finqa::000000025::c0`…) | `data/processed/financebench_passages.parquet`, `processed/finqa_passages.parquet` |
| Découpage FinanceBench | fenêtres de 250 mots, chevauchement de 40, page par page | semaine 1 |
| Découpage FinQA | par structure : phrases entières, tableau gardé entier, 300 mots au plus | `chunkers.py` (`chunk_structure`) |
| Modèle d'embeddings | `BAAI/bge-small-en-v1.5` (384 dimensions, vecteurs normalisés, instruction devant les questions) | `common.py` (`DEFAULT_MODEL`) |
| Index | FAISS `IndexFlatIP` (cosinus, recherche exacte) ; ligne *i* de `passages.parquet` = vecteur *i* | `index/`, `03_build_index.py` |
| Passages transmis au LLM | k = 5 | `common.py` (`DEFAULT_K`) |
| Taille maximale du contexte | 1 600 mots (≈ 2 100 jetons, limite Groq de 8 000 jetons par minute) | `recherche_hybride.py` (`MAX_MOTS`) |
| LLM | Groq, `openai/gpt-oss-20b`, température 0, 800 jetons au plus, raisonnement `low` | `.env`, `src/generation/config.py` |
| Prompt | version `v3` : réponse uniquement à partir des passages, citation `[passage_id]`, phrase d'abstention fixe | `src/generation/prompt.py` |
| Nouvelles tentatives (quota) | 4 au plus | `src/generation/config.py` (`MAX_RETRIES`) |
| Vérification des citations | chaque identifiant cité doit faire partie des passages transmis ; les autres sont signalés « inventés » | `citations.py` |
| Pages | colonne `page` à partir de 0 ; l'interface affiche page + 1 | |

## Ce qui change d'une configuration à l'autre

| Paramètre | `vectoriel` | `hybride` | `hybride_variante` |
|---|---|---|---|
| Recherche | vectorielle sur tout l'index (`retrieval.retrieve`) | graphe puis vecteur (`recherche_hybride.retrieve_hybride`) | hybride + boucle corrective (`variante_corrective.executer`) |
| Graphe | non | `graph/graphe.json` : 932 nœuds, 7 576 relations, FinanceBench seulement ; profondeur 2 ; au-delà de 6 rapports, question jugée trop vague | comme `hybride` |
| Fusion | – | mode `filtre` : vecteur limité aux rapports trouvés par le graphe, puis Reciprocal Rank Fusion avec les passages du graphe (10 candidats par liste, constante 60) | comme `hybride` |
| Question FinQA (`corpus: "finqa"`) ou sans entreprise reconnue | – | retombe sur la recherche vectorielle seule (même résultat que `vectoriel`) | idem au départ |
| Juge | – | – | contrôle gratuit (année ou entreprise de la question absente des passages), puis LLM s'il ne tranche pas |
| Corrections | – | – | 2 au plus : (1) requête reformulée par le LLM + recherche hybride ; (2) requête reformulée sans LLM + recherche vectorielle sans filtre du graphe ; les passages sont fusionnés avec les précédents |
| Si toujours insuffisant | – | – | pas de génération : phrase « information insuffisante » (abstention) |
| Requêtes Groq par question | 1 | 1 | 2 en général, 1 à 5 (mesuré : 52 pour 20 questions) |

## Évaluation (semaine 4)

| Élément | Valeur |
|---|---|
| Version figée | étiquette Git `v-evaluation` (aucune modification du système en regardant les questions d'évaluation) |
| Questions de réglage | `questions_test.json` (9 questions de la semaine 3), exclues de l'évaluation |
| Questions d'évaluation | `evaluation/questions_A.json` (A01–A10, FinanceBench) et `evaluation/questions_B.json` (B01–B10, FinQA et pièges) |
| Pause entre deux cas | 6 s (`--pause 6`), pour rester sous 10 requêtes par minute |
| Mesures | P@5, Recall@5, MRR, nDCG@5 (gains 0/1/2), preuve présente, exactitude, fidélité, sources (0/1/2), abstention, requêtes, temps |
| Commandes | `python evaluation_semaine4.py --verifier …`, `--questions …`, `--metriques` |

Pour tester sans consommer le quota : `$env:LLM_PROVIDER="mock"` (PowerShell) avant la commande.
