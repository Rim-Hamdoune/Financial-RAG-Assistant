## Validation du module de génération

La compilation des modules src/graph/ et src/generation/
a été réalisée sans erreur.

La configuration effective du LLM a été vérifiée :

- Fournisseur : Groq
- Modèle : openai/gpt-oss-20b
- Température : 0.0
- Maximum de tokens : 800
- Version du prompt : v3

Un test de génération en mode mock a été réalisé
à partir du passage réel FB_024555 du corpus FinanceBench.

Résultats :
- Génération simulée : OK.
- Extraction des citations : OK.
- Champ d'abstention : présent.
- Métadonnées de génération : présentes.

Ce test valide le fonctionnement technique du module
sans consommation du quota API Groq.

La qualité réelle des réponses reste à évaluer.


# État d'avancement — Personne A — Semaine 4

## 1. Construction du jeu d'évaluation

- Création de 10 nouvelles questions d'évaluation.
- 4 questions factuelles, 3 multi-informations
  et 3 sans réponse.
- Identification des passages justificatifs.
- Validation structurelle et officielle : aucun problème.
- Publication de evaluation/questions_A.json sur GitHub.

La validation sémantique finale des preuves PDF
et des abstentions reste à terminer.

## 2. Reconstruction du graphe de connaissances

La reconstruction du graphe a été réalisée avec succès.

| Indicateur | Résultat |
|---|---:|
| Noeuds | 932 |
| Relations | 7576 |
| Entreprises | 32 |
| Rapports financiers | 84 |
| Indicateurs financiers | 15 |
| Problèmes de format | 0 |

La comparaison des empreintes SHA-256 confirme
que le graphe reconstruit est identique au graphe initial.

La documentation docs/reconstruction_graphe.md
a été publiée sur GitHub.

## 3. Évaluation de la recherche par graphe

Sur 150 questions FinanceBench :

- Entreprise reconnue : 98,0 %.
- Bon rapport trouvé : 96,7 %.
- Indicateur reconnu : 41,3 %.
- Bonne page parmi les passages : 36,0 %.
- Questions avec passages : 38,7 %.

Le graphe facilite l'identification des rapports
pertinents, mais la localisation précise des passages
reste limitée.

## 4. Validation du module de génération

- Compilation Python sans erreur.
- Fournisseur : Groq.
- Modèle : openai/gpt-oss-20b.
- Température : 0.
- Maximum de tokens : 800.
- Prompt : v3.
- Test de génération en mode mock : réussi.
- Extraction des citations : réussie.
- Présence du champ d'abstention et des métadonnées.

Les dossiers src/graph/ et src/generation/ ainsi que
.env.example et requirements_generation.txt
sont versionnés.

La qualité réelle des réponses reste à évaluer.

## 5. Difficultés et blocages

- Index FAISS non disponible localement.
- Tag v-evaluation non disponible.
- Reconnaissance limitée de certains indicateurs.
- Localisation imprécise de certains passages.

## 6. Travaux restants

- Validation finale des preuves et abstentions.
- Vérification de l'affichage des réponses.
- Exécution des 30 évaluations RAG.
- Annotation manuelle des réponses.
- Validation croisée avec la personne B.
- Analyse de l'apport du graphe.
- Analyse d'au moins deux cas d'échec.
- Finalisation du rapport et de la Pull Request.