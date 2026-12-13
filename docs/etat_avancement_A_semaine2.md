# Etat d'avancement - Partie A (semaine 2) : LLM, prompt, generation
*(2 pages max pour l'ensemble ; remplacer les `__`)*

## 1. Modele choisi
- Mode d'execution : API Groq / local Ollama (barrer) ; modele exact : __ ; date des tests : __.
- Parametres : temperature 0 (reponses factuelles, reproductibles), max_tokens __, effort de raisonnement __.
- Justification : anglais, respect des consignes (contexte seul, citations, abstention), vitesse (__ s par reponse), gratuite
  (quota observe : __), pas de GPU local ni de telechargement.
- Alternatives ecartees : Llama 3.x sur Groq (retires le 16/08/2026), Ollama 3B local (lent sur CPU : __ s), ...
- Limites : internet et cle personnelle requis, quotas, modeles susceptibles d'etre retires (modele configurable dans `.env`).

## 2. Prompt
- Structure : consignes (contexte seul, citation [passage_id], verification societe/annee, tableaux aplatis, phrase d'abstention fixe)
  + passages (identifiant, document, page) + question.
- Fonction `generate(question, passages)` -> {"answer", "cited_ids"} ; citations lues entre crochets.

## 3. Difficultes de generation et solutions
| Version | Probleme observe | Correction |
|---|---|---|
| v1 | __ (ex. reponse tiree de la memoire, pas de citation) | consignes strictes (v2) |
| v2 | __ (ex. annee confondue, id invente) | verification societe/annee + exemple (v3) |
| v3 | __ | __ |
Resultats (cas : __) : ids inventes v1 __ -> v3 __ ; abstention correcte __ % -> __ % ; bonne valeur __ % -> __ %.

## 4. Tests FinanceBench et question hors corpus
Voir `results/prompt_tests.csv` et le tableau des tests commun (recuperation, reponse, sources, information absente).

## 5. Suite
- __
