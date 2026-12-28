# Évaluation de la semaine 4 : tableau comparatif des trois configurations

20 questions (factuelle : 8, multi : 6, sans_reponse : 6) × 3 configurations ; même corpus, même index, même LLM, k = 5.

Couverture des jugements de pertinence : 210/210 passages transmis jugés (100 %). Cas notés en exactitude : 60/60. Un passage est pertinent s'il est noté 2 ou s'il est un passage justificatif ; Recall@5 et nDCG@5 ne voient que les passages pertinents connus (jugés ou justificatifs). Les questions sans réponse sont exclues des mesures de récupération.

## Par configuration (toutes les questions)

| Configuration | P@5 | Recall@5 | MRR | nDCG@5 | Preuve présente | Exactitude (0-2) | Fidélité (0-2) | Sources (0-2) | Abstention correcte | Refus injustifié | Corrections | Requêtes Groq | Temps moyen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vectoriel | 0.20 | 0.45 | 0.47 | 0.58 | 9/14 | 1.40 | 1.78 | 1.78 | 6/6 | 5/14 | 0 | 20 | 8.0 s |
| hybride | 0.26 | 0.52 | 0.54 | 0.72 | 9/14 | 1.40 | 1.78 | 1.78 | 6/6 | 5/14 | 0 | 20 | 4.2 s |
| hybride_variante | 0.27 | 0.55 | 0.57 | 0.72 | 10/14 | 1.50 | 1.80 | 1.80 | 6/6 | 4/14 | 17 | 52 | 23.2 s |

## Catégorie « factuelle »

| Configuration | P@5 | Recall@5 | MRR | nDCG@5 | Preuve présente | Exactitude (0-2) | Fidélité (0-2) | Sources (0-2) | Abstention correcte | Refus injustifié | Corrections | Requêtes Groq | Temps moyen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vectoriel | 0.23 | 0.62 | 0.55 | 0.66 | 7/8 | 1.50 | 1.71 | 1.71 | – | 1/8 | 0 | 8 | 10.1 s |
| hybride | 0.33 | 0.75 | 0.65 | 0.87 | 7/8 | 1.50 | 1.71 | 1.71 | – | 1/8 | 0 | 8 | 4.2 s |
| hybride_variante | 0.33 | 0.75 | 0.65 | 0.87 | 7/8 | 1.50 | 1.71 | 1.71 | – | 1/8 | 0 | 16 | 25.5 s |

## Catégorie « multi »

| Configuration | P@5 | Recall@5 | MRR | nDCG@5 | Preuve présente | Exactitude (0-2) | Fidélité (0-2) | Sources (0-2) | Abstention correcte | Refus injustifié | Corrections | Requêtes Groq | Temps moyen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vectoriel | 0.17 | 0.21 | 0.37 | 0.47 | 2/6 | 0.67 | 2.00 | 2.00 | – | 4/6 | 0 | 6 | 4.0 s |
| hybride | 0.17 | 0.21 | 0.39 | 0.54 | 2/6 | 0.67 | 2.00 | 2.00 | – | 4/6 | 0 | 6 | 3.8 s |
| hybride_variante | 0.20 | 0.29 | 0.47 | 0.53 | 3/6 | 1.00 | 2.00 | 2.00 | – | 3/6 | 5 | 18 | 22.2 s |

## Catégorie « sans_reponse »

| Configuration | P@5 | Recall@5 | MRR | nDCG@5 | Preuve présente | Exactitude (0-2) | Fidélité (0-2) | Sources (0-2) | Abstention correcte | Refus injustifié | Corrections | Requêtes Groq | Temps moyen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vectoriel | – | – | – | – | – | 2.00 | – | – | 6/6 | – | 0 | 6 | 9.3 s |
| hybride | – | – | – | – | – | 2.00 | – | – | 6/6 | – | 0 | 6 | 4.7 s |
| hybride_variante | – | – | – | – | – | 2.00 | – | – | 6/6 | – | 12 | 18 | 21.3 s |

## Apport du graphe (vectoriel → hybride)

| Question | Catégorie | vectoriel | hybride | Changement |
|---|---|---|---|---|
| A01 | factuelle | answer, preuve 1, exactitude 2 | answer, preuve 1, exactitude 2 | = |
| A02 | factuelle | answer, preuve 1, exactitude 2 | answer, preuve 1, exactitude 2 | = |
| A03 | factuelle | answer, preuve 1, exactitude 2 | answer, preuve 1, exactitude 2 | = |
| A04 | factuelle | answer, preuve 1, exactitude 2 | answer, preuve 1, exactitude 2 | = |
| A05 | multi | answer, preuve 0, exactitude 2 | answer, preuve 0, exactitude 2 | = |
| A06 | multi | abstain, preuve 1, exactitude 0 | abstain, preuve 1, exactitude 0 | = |
| A07 | multi | answer, preuve 1, exactitude 2 | answer, preuve 1, exactitude 2 | = |
| A08 | sans_reponse | abstain, exactitude 2 | abstain, exactitude 2 | = |
| A09 | sans_reponse | abstain, exactitude 2 | abstain, exactitude 2 | = |
| A10 | sans_reponse | abstain, exactitude 2 | abstain, exactitude 2 | = |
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
| A01 | factuelle | answer, preuve 1, exactitude 2 | answer, preuve 1, exactitude 2 | = |
| A02 | factuelle | answer, preuve 1, exactitude 2 | answer, preuve 1, exactitude 2 | = |
| A03 | factuelle | answer, preuve 1, exactitude 2 | answer, preuve 1, exactitude 2 | = |
| A04 | factuelle | answer, preuve 1, exactitude 2 | answer, preuve 1, exactitude 2 | = |
| A05 | multi | answer, preuve 0, exactitude 2 | answer, preuve 0, exactitude 2 | = |
| A06 | multi | abstain, preuve 1, exactitude 0 | abstain, preuve 1, exactitude 0 | = |
| A07 | multi | answer, preuve 1, exactitude 2 | answer, preuve 1, exactitude 2 | = |
| A08 | sans_reponse | abstain, exactitude 2 | abstain, exactitude 2 | = |
| A09 | sans_reponse | abstain, exactitude 2 | abstain, exactitude 2 | = |
| A10 | sans_reponse | abstain, exactitude 2 | abstain, exactitude 2 | = |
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
| A01 | hybride | answer | 0.60 | 0.75 | 0.85 | 2.00 | 2.00 | 2.00 | 1.00 | 1.39 s |
| A01 | hybride_variante | answer | 0.60 | 0.75 | 0.85 | 2.00 | 2.00 | 2.00 | 2.00 | 64.91 s |
| A01 | vectoriel | answer | 0.40 | 0.50 | 0.54 | 2.00 | 2.00 | 2.00 | 1.00 | 19.51 s |
| A02 | hybride | answer | 0.60 | 0.75 | 0.92 | 2.00 | 2.00 | 2.00 | 1.00 | 0.91 s |
| A02 | hybride_variante | answer | 0.60 | 0.75 | 0.92 | 2.00 | 2.00 | 2.00 | 2.00 | 12.92 s |
| A02 | vectoriel | answer | 0.20 | 0.25 | 0.45 | 2.00 | 2.00 | 2.00 | 1.00 | 0.71 s |
| A03 | hybride | answer | 0.40 | 0.50 | 0.74 | 2.00 | 2.00 | 2.00 | 1.00 | 10.69 s |
| A03 | hybride_variante | answer | 0.40 | 0.50 | 0.74 | 2.00 | 2.00 | 2.00 | 2.00 | 23.48 s |
| A03 | vectoriel | answer | 0.20 | 0.25 | 0.41 | 2.00 | 2.00 | 2.00 | 1.00 | 1.18 s |
| A04 | hybride | answer | 0.20 | 1.00 | 0.99 | 2.00 | 2.00 | 2.00 | 1.00 | 3.77 s |
| A04 | hybride_variante | answer | 0.20 | 1.00 | 0.99 | 2.00 | 2.00 | 2.00 | 2.00 | 41.72 s |
| A04 | vectoriel | answer | 0.20 | 1.00 | 0.48 | 2.00 | 2.00 | 2.00 | 1.00 | 23.75 s |
| A05 | hybride | answer | 0.40 | 0.50 | 0.61 | 2.00 | 2.00 | 2.00 | 1.00 | 0.91 s |
| A05 | hybride_variante | answer | 0.40 | 0.50 | 0.61 | 2.00 | 2.00 | 2.00 | 2.00 | 12.72 s |
| A05 | vectoriel | answer | 0.40 | 0.50 | 0.54 | 2.00 | 2.00 | 2.00 | 1.00 | 2.09 s |
| A06 | hybride | abstain | 0.40 | 0.40 | 0.58 | 0.00 | – | – | 1.00 | 3.78 s |
| A06 | hybride_variante | abstain | 0.40 | 0.40 | 0.55 | 0.00 | – | – | 4.00 | 34.66 s |
| A06 | vectoriel | abstain | 0.40 | 0.40 | 0.51 | 0.00 | – | – | 1.00 | 0.66 s |
| A07 | hybride | answer | 0.20 | 0.33 | 0.68 | 2.00 | 2.00 | 2.00 | 1.00 | 3.60 s |
| A07 | hybride_variante | answer | 0.20 | 0.33 | 0.68 | 2.00 | 2.00 | 2.00 | 2.00 | 19.68 s |
| A07 | vectoriel | answer | 0.20 | 0.33 | 0.45 | 2.00 | 2.00 | 2.00 | 1.00 | 15.75 s |
| A08 | hybride | abstain | – | – | – | 2.00 | – | – | 1.00 | 3.52 s |
| A08 | hybride_variante | abstain | – | – | – | 2.00 | – | – | 4.00 | 33.28 s |
| A08 | vectoriel | abstain | – | – | – | 2.00 | – | – | 1.00 | 21.82 s |
| A09 | hybride | abstain | – | – | – | 2.00 | – | – | 1.00 | 9.62 s |
| A09 | hybride_variante | abstain | – | – | – | 2.00 | – | – | 4.00 | 46.13 s |
| A09 | vectoriel | abstain | – | – | – | 2.00 | – | – | 1.00 | 21.92 s |
| A10 | hybride | abstain | – | – | – | 2.00 | – | – | 1.00 | 0.30 s |
| A10 | hybride_variante | abstain | – | – | – | 2.00 | – | – | 4.00 | 12.07 s |
| A10 | vectoriel | abstain | – | – | – | 2.00 | – | – | 1.00 | 0.45 s |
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
