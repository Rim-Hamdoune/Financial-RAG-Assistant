# Évaluation de la semaine 4 : tableau comparatif des trois configurations

10 questions (factuelle : 4, multi : 3, sans_reponse : 3) × 3 configurations ; même corpus, même index, même LLM, k = 5.

Couverture des jugements de pertinence : 105/105 passages transmis jugés (100 %). Cas notés en exactitude : 30/30. Un passage est pertinent s'il est noté 2 ou s'il est un passage justificatif ; Recall@5 et nDCG@5 ne voient que les passages pertinents connus (jugés ou justificatifs). Les questions sans réponse sont exclues des mesures de récupération.

## Par configuration (toutes les questions)

| Configuration | P@5 | Recall@5 | MRR | nDCG@5 | Preuve présente | Exactitude (0-2) | Fidélité (0-2) | Sources (0-2) | Abstention correcte | Refus injustifié | Corrections | Requêtes Groq | Temps moyen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vectoriel | 0.11 | 0.43 | 0.24 | 0.68 | 3/7 | 1.00 | 1.33 | 1.33 | 3/3 | 4/7 | 0 | 10 | 5.3 s |
| hybride | 0.11 | 0.43 | 0.24 | 0.68 | 3/7 | 1.00 | 1.33 | 1.33 | 3/3 | 4/7 | 0 | 10 | 4.6 s |
| hybride_variante | 0.14 | 0.50 | 0.31 | 0.68 | 4/7 | 1.20 | 1.50 | 1.50 | 3/3 | 3/7 | 9 | 24 | 16.3 s |

## Catégorie « factuelle »

| Configuration | P@5 | Recall@5 | MRR | nDCG@5 | Preuve présente | Exactitude (0-2) | Fidélité (0-2) | Sources (0-2) | Abstention correcte | Refus injustifié | Corrections | Requêtes Groq | Temps moyen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vectoriel | 0.20 | 0.75 | 0.42 | 0.86 | 3/4 | 1.00 | 1.33 | 1.33 | – | 1/4 | 0 | 4 | 8.9 s |
| hybride | 0.20 | 0.75 | 0.42 | 0.86 | 3/4 | 1.00 | 1.33 | 1.33 | – | 1/4 | 0 | 4 | 4.1 s |
| hybride_variante | 0.20 | 0.75 | 0.42 | 0.86 | 3/4 | 1.00 | 1.33 | 1.33 | – | 1/4 | 0 | 8 | 15.2 s |

## Catégorie « multi »

| Configuration | P@5 | Recall@5 | MRR | nDCG@5 | Preuve présente | Exactitude (0-2) | Fidélité (0-2) | Sources (0-2) | Abstention correcte | Refus injustifié | Corrections | Requêtes Groq | Temps moyen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vectoriel | 0.00 | 0.00 | 0.00 | 0.45 | 0/3 | 0.00 | – | – | – | 3/3 | 0 | 3 | 1.8 s |
| hybride | 0.00 | 0.00 | 0.00 | 0.45 | 0/3 | 0.00 | – | – | – | 3/3 | 0 | 3 | 4.8 s |
| hybride_variante | 0.07 | 0.17 | 0.17 | 0.45 | 1/3 | 0.67 | 2.00 | 2.00 | – | 2/3 | 3 | 10 | 22.0 s |

## Catégorie « sans_reponse »

| Configuration | P@5 | Recall@5 | MRR | nDCG@5 | Preuve présente | Exactitude (0-2) | Fidélité (0-2) | Sources (0-2) | Abstention correcte | Refus injustifié | Corrections | Requêtes Groq | Temps moyen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vectoriel | – | – | – | – | – | 2.00 | – | – | 3/3 | – | 0 | 3 | 4.0 s |
| hybride | – | – | – | – | – | 2.00 | – | – | 3/3 | – | 0 | 3 | 4.9 s |
| hybride_variante | – | – | – | – | – | 2.00 | – | – | 3/3 | – | 6 | 6 | 12.1 s |

## Apport du graphe (vectoriel → hybride)

| Question | Catégorie | vectoriel | hybride | Changement |
|---|---|---|---|---|
| B01 | factuelle | answer, preuve 1, exactitude 2 | answer, preuve 1, exactitude 2 | = |
| B02 | factuelle | answer, preuve 1, exactitude 0 | answer, preuve 1, exactitude 0 | = |
| B03 | factuelle | abstain, preuve 0, exactitude 0 | abstain, preuve 0, exactitude 0 | = |
| B04 | factuelle | answer, preuve 1, exactitude 2 | answer, preuve 1, exactitude 2 | = |
| B05 | multi | abstain, preuve 0, exactitude 0 | abstain, preuve 0, exactitude 0 | = |
| B06 | multi | abstain, preuve 0, exactitude 0 | abstain, preuve 0, exactitude 0 | = |
| B07 | multi | abstain, preuve 0, exactitude 0 | abstain, preuve 0, exactitude 0 | = |
| B08 | sans_reponse | abstain, exactitude 2 | abstain, exactitude 2 | = |
| B09 | sans_reponse | abstain, exactitude 2 | abstain, exactitude 2 | = |
| B10 | sans_reponse | abstain, exactitude 2 | abstain, exactitude 2 | = |

## Apport de la variante (hybride → hybride + variante)

| Question | Catégorie | hybride | hybride_variante | Changement |
|---|---|---|---|---|
| B01 | factuelle | answer, preuve 1, exactitude 2 | answer, preuve 1, exactitude 2 | = |
| B02 | factuelle | answer, preuve 1, exactitude 0 | answer, preuve 1, exactitude 0 | = |
| B03 | factuelle | abstain, preuve 0, exactitude 0 | abstain, preuve 0, exactitude 0 | = |
| B04 | factuelle | answer, preuve 1, exactitude 2 | answer, preuve 1, exactitude 2 | = |
| B05 | multi | abstain, preuve 0, exactitude 0 | abstain, preuve 0, exactitude 0 | = |
| B06 | multi | abstain, preuve 0, exactitude 0 | abstain, preuve 0, exactitude 0 | = |
| B07 | multi | abstain, preuve 0, exactitude 0 | answer, preuve 1, exactitude 2 | mieux |
| B08 | sans_reponse | abstain, exactitude 2 | abstain, exactitude 2 | = |
| B09 | sans_reponse | abstain, exactitude 2 | abstain, exactitude 2 | = |
| B10 | sans_reponse | abstain, exactitude 2 | abstain, exactitude 2 | = |

## Détail par question

| Question | Configuration | Obtenu | P@5 | Recall@5 | nDCG@5 | Exactitude | Fidélité | Sources | Requêtes | Temps |
|---|---|---|---|---|---|---|---|---|---|---|
| B01 | hybride | answer | 0.40 | 1.00 | 0.83 | 2.00 | 2.00 | 2.00 | 1.00 | 1.19 s |
| B01 | hybride_variante | answer | 0.40 | 1.00 | 0.83 | 2.00 | 2.00 | 2.00 | 2.00 | 2.07 s |
| B01 | vectoriel | answer | 0.40 | 1.00 | 0.83 | 2.00 | 2.00 | 2.00 | 1.00 | 19.86 s |
| B02 | hybride | answer | 0.20 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 | 1.00 | 0.83 s |
| B02 | hybride_variante | answer | 0.20 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 | 2.00 | 11.08 s |
| B02 | vectoriel | answer | 0.20 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 | 1.00 | 0.94 s |
| B03 | hybride | abstain | 0.00 | 0.00 | 0.75 | 0.00 | – | – | 1.00 | 10.68 s |
| B03 | hybride_variante | abstain | 0.00 | 0.00 | 0.75 | 0.00 | – | – | 2.00 | 20.91 s |
| B03 | vectoriel | abstain | 0.00 | 0.00 | 0.75 | 0.00 | – | – | 1.00 | 4.11 s |
| B04 | hybride | answer | 0.20 | 1.00 | 0.84 | 2.00 | 2.00 | 2.00 | 1.00 | 3.90 s |
| B04 | hybride_variante | answer | 0.20 | 1.00 | 0.84 | 2.00 | 2.00 | 2.00 | 2.00 | 26.56 s |
| B04 | vectoriel | answer | 0.20 | 1.00 | 0.84 | 2.00 | 2.00 | 2.00 | 1.00 | 10.57 s |
| B05 | hybride | abstain | 0.00 | 0.00 | 0.24 | 0.00 | – | – | 1.00 | 10.15 s |
| B05 | hybride_variante | abstain | 0.00 | 0.00 | 0.12 | 0.00 | – | – | 5.00 | 39.95 s |
| B05 | vectoriel | abstain | 0.00 | 0.00 | 0.24 | 0.00 | – | – | 1.00 | 0.73 s |
| B06 | hybride | abstain | 0.00 | 0.00 | 0.46 | 0.00 | – | – | 1.00 | 3.80 s |
| B06 | hybride_variante | abstain | 0.00 | 0.00 | 0.46 | 0.00 | – | – | 2.00 | 14.25 s |
| B06 | vectoriel | abstain | 0.00 | 0.00 | 0.46 | 0.00 | – | – | 1.00 | 0.95 s |
| B07 | hybride | abstain | 0.00 | 0.00 | 0.64 | 0.00 | – | – | 1.00 | 0.43 s |
| B07 | hybride_variante | answer | 0.20 | 0.50 | 0.78 | 2.00 | 2.00 | 2.00 | 3.00 | 11.80 s |
| B07 | vectoriel | abstain | 0.00 | 0.00 | 0.64 | 0.00 | – | – | 1.00 | 3.72 s |
| B08 | hybride | abstain | – | – | – | 2.00 | – | – | 1.00 | 10.26 s |
| B08 | hybride_variante | abstain | – | – | – | 2.00 | – | – | 1.00 | 0.85 s |
| B08 | vectoriel | abstain | – | – | – | 2.00 | – | – | 1.00 | 10.56 s |
| B09 | hybride | abstain | – | – | – | 2.00 | – | – | 1.00 | 3.84 s |
| B09 | hybride_variante | abstain | – | – | – | 2.00 | – | – | 1.00 | 0.67 s |
| B09 | vectoriel | abstain | – | – | – | 2.00 | – | – | 1.00 | 0.63 s |
| B10 | hybride | abstain | – | – | – | 2.00 | – | – | 1.00 | 0.63 s |
| B10 | hybride_variante | abstain | – | – | – | 2.00 | – | – | 4.00 | 34.63 s |
| B10 | vectoriel | abstain | – | – | – | 2.00 | – | – | 1.00 | 0.67 s |
