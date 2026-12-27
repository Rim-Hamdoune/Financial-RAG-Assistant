# Documentation de reconstruction du graphe de connaissances

## 1. Objectif

Ce document décrit la procédure de reconstruction du graphe
de connaissances du projet Financial-RAG-Assistant.

L'objectif est de garantir la reproductibilité du graphe,
la conformité de son format et son intégration dans le
système de recherche hybride.

## 2. Prérequis

- Python 3.11 ou supérieur
- Environnement virtuel Python
- NetworkX
- Pandas
- PyArrow

Installation des dépendances :

```bash
pip install -r requirements.txt
pip install -r requirements_generation.txt
pip install networkx pandas pyarrow
```

## 3. Sources de données

La construction du graphe repose sur :

- data/processed/financebench_passages.parquet
- financebench_document_information.jsonl

Le corpus FinanceBench utilisé contient :

- 32 620 passages
- 84 rapports financiers
- 32 entreprises

Les métadonnées permettent d'identifier les entreprises,
les années fiscales et les types de rapports financiers.

## 4. Organisation du code

Les modules de construction du graphe sont regroupés
dans le dossier src/graph/ :

| Fichier | Rôle |
|---|---|
| build_graph.py | Construction du graphe complet |
| extraction.py | Extraction des indicateurs et valeurs |
| kg.py | Gestion du graphe de connaissances |
| schema.py | Définition du schéma du graphe |
| export_graphe.py | Export vers le format commun |
| verifier.py | Vérification des relations |

## 5. Processus de construction

La construction repose sur les étapes suivantes :

1. Chargement des passages FinanceBench.
2. Exploitation des métadonnées des rapports.
3. Harmonisation des noms des entreprises.
4. Identification des indicateurs financiers.
5. Extraction des valeurs et des années associées.
6. Création des noeuds et des relations avec NetworkX.
7. Association des identifiants des passages aux relations.
8. Export du graphe vers le format commun.
9. Vérification de la conformité du format.

L'extraction repose sur les métadonnées et des règles
d'extraction, sans appel à un LLM.

## 6. Schéma du graphe

### Types de noeuds

- Entreprise
- Rapport
- Section
- Indicateur
- Annee

### Types de relations

- PUBLIE : association entre une entreprise et un rapport.
- CONTIENT : association entre un rapport et une section.
- DECLARE : association entre un rapport et un indicateur.
- CONCERNE : association entre un indicateur et une année.

Les relations DECLARE peuvent contenir une valeur
financière et une année.

Les relations conservent les identifiants des passages
justificatifs dans l'attribut passage_ids.

## 7. Procédure de reconstruction

Les commandes suivantes doivent être exécutées depuis
la racine du projet.

### 7.1. Test préalable

```bash
python tests/test_smoke.py
```

Résultat obtenu :

```text
OK (partie A)
format commun OK
```

### 7.2. Construction du graphe

```bash
python -m src.graph.build_graph
```

### 7.3. Fichiers générés

- data/graph/kg.json
- graph/graphe.json
- results/graph_stats.json

Le fichier graph/graphe.json est utilisé par le module
de recherche par graphe.

### 7.4. Vérification des statistiques

Sous PowerShell :

```powershell
Get-Content results/graph_stats.json -Encoding UTF8
```

### 7.5. Test de la recherche par graphe

```bash
python recherche_graphe.py
```

### 7.6. Évaluation sur FinanceBench

```bash
python recherche_graphe.py --eval
```

## 8. Résultats de la reconstruction

Reconstruction exécutée le 27 décembre 2026.

### Statistiques générales

| Indicateur | Résultat |
|---|---:|
| Nombre de noeuds | 932 |
| Nombre de relations | 7576 |
| Entreprises | 32 |
| Rapports financiers | 84 |
| Mentions | 18278 |
| Déclarations extraites | 6272 |

### Distribution des noeuds

| Type | Nombre |
|---|---:|
| Entreprise | 32 |
| Rapport | 84 |
| Section | 761 |
| Indicateur | 15 |
| Annee | 40 |
| Total | 932 |

### Distribution des relations

| Type | Nombre |
|---|---:|
| PUBLIE | 84 |
| CONTIENT | 761 |
| DECLARE | 6526 |
| CONCERNE | 205 |
| Total | 7576 |

### Validation du format commun

```text
932 noeuds, 7576 relations
problèmes de format : 0
```

La reconstruction a reproduit les mêmes nombres de
noeuds et de relations que le graphe précédent.

La conformité du format commun est validée.

## 9. Évaluation de la recherche par graphe

L'évaluation a été réalisée sur 150 questions FinanceBench.

| Métrique | Résultat |
|---|---:|
| Entreprise reconnue | 98,0 % |
| Indicateur reconnu | 41,3 % |
| Bon rapport trouvé | 96,7 % |
| Bonne page parmi les passages | 36,0 % |
| Questions avec passages | 38,7 % |
| Médiane des passages retrouvés | 39 |

### Résultats par catégorie

| Catégorie | Bon rapport | Bonne page |
|---|---:|---:|
| domain-relevant | 100,0 % | 14,0 % |
| metrics-generated | 100,0 % | 72,0 % |
| novel-generated | 90,0 % | 22,0 % |

## 10. Analyse et limites

Le graphe permet une identification efficace des
entreprises et des rapports financiers pertinents.

Cependant, la reconnaissance des indicateurs et la
localisation précise des passages restent limitées.

Les principales difficultés identifiées sont :

- La diversité des formulations des indicateurs financiers.
- L'aplatissement des tableaux lors de l'extraction PDF.
- L'association des valeurs aux années fiscales.
- Les variations des noms des entreprises.
- La présence de valeurs numériques parasites.

Ces limites motivent l'utilisation d'une recherche hybride
combinant le graphe et la recherche vectorielle.

L'apport réel de cette combinaison sera mesuré lors de
l'évaluation comparative des trois configurations RAG.

## 11. Conclusion

La reconstruction du graphe a été réalisée avec succès.

Les tests préalables sont validés et aucun problème
de format n'a été détecté.

Le graphe reconstruit est compatible avec le format
commun utilisé par le module de recherche.

## 12. Vérification de la reproductibilité

Une comparaison des empreintes SHA-256 du graphe initial
et du graphe reconstruit a été réalisée.

```powershell
(Get-FileHash graph/graphe.json).Hash -eq (Get-FileHash "$env:TEMP/graphe_avant_reconstruction_A.json").Hash
```

Résultat obtenu : True.

Les deux fichiers sont strictement identiques.
La reproductibilité du graphe est ainsi confirmée
dans les conditions de cette exécution.