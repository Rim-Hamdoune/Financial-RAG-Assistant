# État d'avancement : personne B (Rim Hamdoune), semaine 4

Partie B : récupération, variante corrective, application. Version évaluée : étiquette `v-evaluation`.

## 1. Ce qui a été fait

- **Script d'évaluation** `evaluation_semaine4.py` (sur `main`) : vérification des fichiers de questions,
  exécution des 3 configurations avec reprise, modèle d'annotation, calcul des mesures et du tableau comparatif
  (`results/evaluation/tableau_comparatif.md`, `metriques.csv`).
- **Index** transmis à la personne A (34 047 passages, 384 dimensions), en dehors de GitHub.
- **10 questions** `evaluation/questions_B.json` : 4 factuelles et 3 multi-informations FinQA (calculs sur deux
  valeurs : variation en pourcentage, moyenne, ratio), 3 pièges sans réponse (année absente du corpus, conseil
  d'investissement, cours de bourse d'un jour précis). Valeurs attendues et passages justificatifs vérifiés dans les
  extraits ; contrôle `--verifier` : aucun problème.
- **30 exécutions** (10 questions × 3 configurations, 44 requêtes Groq) et **30 annotations**
  (`evaluation/annotations_B.csv`) avec la grille 0/1/2 et une justification par cas. Annotation préparée avec l'aide
  d'un assistant IA (lecture de chaque passage transmis), puis relue et validée par Rim.
- **Tableau comparatif final** sur les 20 questions (60 cas, 210/210 passages jugés).

## 2. Résultats (20 questions, 60 cas)

| Configuration | nDCG@5 | MRR | Preuve présente | Exactitude (0-2) | Refus corrects | Refus à tort | Requêtes | Temps moyen |
|---|---|---|---|---|---|---|---|---|
| vectoriel | 0,58 | 0,47 | 9/14 | 1,40 | 6/6 | 5/14 | 20 | 8,0 s |
| hybride | **0,72** | 0,54 | 9/14 | 1,40 | 6/6 | 5/14 | 20 | 4,2 s |
| hybride + variante | 0,72 | **0,57** | **10/14** | **1,50** | 6/6 | **4/14** | 52 | 23,2 s |

Sur les 10 questions de B : FinQA n'est pas couvert par le graphe, donc vectoriel et hybride sont identiques ;
2 réponses justes sur 7 (B01, B04), 3 avec la variante (B07) ; 1 réponse fausse (B02) ; 4 refus à tort (3 avec la
variante) ; 9 refus corrects sur 9 pour les pièges. Les temps comprennent les attentes dues au quota Groq : ils
servent à comparer les ordres de grandeur, pas à mesurer finement.

## 3. Apport de la variante (hybride → hybride + variante)

- **Réponse rattrapée : 1 (B07)**. Le juge déclare les passages insuffisants (seuls des tableaux 2006 de la même
  entreprise) ; la requête reformulée fait entrer `finqa::000000248::c2`, et la réponse devient juste
  (124 / 623 = 19,9 %, citée). Exactitude sur les 6 questions multi : 0,67 → 1,00.
- **Réponse perdue : aucune.** Les 6 questions sans réponse restent toutes refusées.
- **Coût** : 17 corrections, 52 requêtes au lieu de 20 (× 2,6), temps moyen 4,2 s → 23,2 s (× 5,5). Le surcoût
  porte surtout sur les questions sans réponse (12 corrections et 18 requêtes pour le même résultat que l'hybride)
  et sur les questions déjà justes (1 jugement de plus par question, sans changement).
- **Le juge est trop indulgent** : pour B02, B03 et B06, il déclare les passages suffisants alors que la réponse est
  fausse (B02) ou que le générateur s'abstient (B03, B06) ; la correction n'est donc jamais tentée.

## 4. Analyse de 3 échecs (récupération et contrôle)

| Cas | Ce qui s'est passé | Cause | Piste |
|---|---|---|---|
| **B02** (Snap-on, provision 2013 : 14,9 M$) | Le bon passage `238::c2` est **au rang 1**, mais le LLM répond 38,3 M$, lu dans le tableau d'une autre entreprise (`282::c1`), et cite un identifiant incomplet (`finqa::000000282`), signalé comme inventé. Mêmes réponses dans les 3 configurations. | 4 des 5 passages sont des tableaux « allowance for doubtful accounts » d'autres entreprises ; les extraits FinQA ne portent pas le nom de l'entreprise, ni le générateur ni le juge ne peuvent les distinguer. | Ajouter le nom de l'entreprise en tête de chaque passage FinQA ; transformer en abstention une réponse dont la seule citation est invalide. |
| **B05, B06** (calculs sans nom d'entreprise) | Le passage justificatif n'est jamais dans les 5 premiers ; refus à tort dans les 3 configurations. Pour B05, la variante fait 2 corrections (5 requêtes) sans le trouver, et le nDCG baisse (0,24 → 0,12). | Questions FinQA écrites pour un extrait précis : sans entreprise ni rapport, le vocabulaire (« lending-related commitments », « operating income ») est commun à des dizaines de rapports ; le graphe ne couvre pas FinQA. | En-têtes contextuels pour FinQA ; dans l'interface, demander l'entreprise et l'année (consignes de formulation déjà affichées). |
| **B03** (American Tower, taux sans risque 2007) | Les passages sont bien d'American Tower ou parlent de taux sans risque, mais pas le bon tableau (`349::c3`) ; le juge les déclare suffisants (0 correction), puis le générateur s'abstient. | Le contrôle gratuit ne vérifie que l'entreprise et l'année, et le juge LLM s'arrête à la proximité du sujet. | Faire vérifier au juge la présence de l'indicateur demandé, et lancer une correction quand le générateur s'abstient. |

## 5. Compromis qualité, temps et complexité

| Configuration | Qualité | Temps et coût | Complexité | Usage conseillé |
|---|---|---|---|---|
| vectoriel | référence ; moins bon classement sur FinanceBench | 1 requête | la plus simple | base de comparaison |
| hybride | même exactitude, meilleur classement (nDCG 0,58 → 0,72) | 1 requête, aussi rapide | graphe à construire et à maintenir (FinanceBench seulement) | **configuration par défaut** |
| hybride + variante | + 1 réponse (multi-informations), aucune perte | × 2,6 requêtes, × 5,5 temps ; le quota gratuit (100 requêtes par jour) limite à environ 40 questions par jour | boucle, juge, 2 reformulations | questions multi-informations, quand l'hybride refuse |

## 6. Relecture croisée (3 questions de A)

Questions relues : A05, A06 et A07 (`evaluation/annotations_A.csv`).

- **A05** (PepsiCo, variation du chiffre d'affaires) : d'accord. La réponse est juste et citée depuis `FB_027821`,
  qui n'est pas le passage justificatif prévu mais contient les deux montants ; la mesure « preuve présente = 0 »
  sous-estime donc ce cas.
- **A06** (Adobe contre AMD) : d'accord avec le refus à tort (exactitude 0) : aucun passage AMD n'est retrouvé,
  même après les 2 corrections de la variante.
- **A07** (marge opérationnelle de Microsoft) : d'accord : 88 523 / 211 915 = 41,8 %, soutenu par `FB_024523`.

## 7. Stabilisation

- [x] Les 3 configurations testées dans l'interface (réponse, sources, pages, relations, décisions de la variante).
- [x] Lancement depuis un clone neuf en suivant le README (section « Semaine 4 »), avec l'index transmis.
- [x] Reconstruction de l'index décrite dans le README ; celle du graphe dans `docs/reconstruction_graphe.md`.
- [x] Paramètres complets des 3 configurations : `docs/parametres_configurations.md`.
- Aucun problème rencontré lors du test depuis un clone neuf.

## 8. Points restant à traiter

- Limite connue des mesures : la pertinence n'est connue que pour les passages transmis et les passages
  justificatifs ; une preuve alternative juste (A05) compte comme absente.
- Pistes non réalisées (le système est figé pour l'évaluation) : en-têtes avec le nom de l'entreprise pour FinQA,
  juge plus strict sur l'indicateur demandé, abstention quand la seule citation est invalide.
- Jeu d'évaluation petit (20 questions) : les écarts d'une question (B07) ne sont qu'une tendance.
