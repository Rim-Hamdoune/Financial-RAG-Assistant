# Format commun du graphe de connaissances (proposition)

But : que la personne A (construction du graphe) et la personne B (recherche dans le graphe)
travaillent en parallèle. A enregistre son graphe avec `graphe.sauvegarder()`, B le relit avec
`graphe.charger()`. Le code est dans `graphe.py`.

## Fichiers

| Fichier | Qui | Contenu |
|---|---|---|
| `graph/graphe_essai.json` | B | Graphe d'essai sans LLM (métadonnées, sections, mots-clés), pour tester la recherche |
| `graph/graphe.json` | A | Le vrai graphe (livrable) |

Format : `networkx.MultiDiGraph` enregistré en JSON (`node_link_data`, clé `relations`).

## Noeuds

Identifiant `type:nom_normalisé` (minuscules, sans ponctuation), par exemple `entreprise:3m`,
`rapport:3m_2018_10k`, `indicateur:capital_expenditure`.

| Attribut | Obligatoire | Exemple |
|---|---|---|
| `type` | oui | `entreprise`, `secteur`, `rapport`, `annee`, `section`, `indicateur` |
| `nom` | oui | `3M` |
| `alias` | oui (liste, peut être vide) | `["3m company", "mmm"]` : sert à retrouver l'entité dans une question |
| autres | non | `annee`, `type_doc`, `entreprise` pour un rapport |

## Relations

| Attribut | Obligatoire | Exemple |
|---|---|---|
| `type` | oui | `PUBLIE`, `CONCERNE`, `CONTIENT`, `DECLARE`, `APPARTIENT_A` |
| `passage_ids` | **oui, jamais vide** | `["FB_000412", "FB_000413"]` : les passages qui justifient la relation |
| autres | non | `valeur`, `unite`, `annee`, `origine` (`metadonnees`, `mots-cles`, `llm`) |

Relations proposées : entreprise -PUBLIE-> rapport ; rapport -CONCERNE-> annee ;
rapport -CONTIENT-> section ; rapport -DECLARE-> indicateur (avec `valeur` et `annee` quand le LLM les extrait) ;
entreprise -APPARTIENT_A-> secteur.

## Règles

- Utiliser `graphe.ajouter_noeud()` et `graphe.ajouter_relation()` : ils normalisent les noms
  et fusionnent les doublons (même relation, mêmes attributs → passages réunis).
- Harmoniser les noms avant d'ajouter (« 3M Company » → entité `3M`, alias `3m company`).
- Lancer `graphe.verifier(g, ensemble_des_passage_ids)` avant d'enregistrer : il signale les
  types inconnus et les relations sans passage ou avec des passages qui n'existent pas.
