# Tests de la semaine 3 : 3 configurations

9 questions × 3 configurations ; même index, même LLM, même prompt. Traces : results/traces/traces.jsonl.

## Synthèse par configuration

| Configuration | Comportement attendu | Citations valides | Tous les rapports attendus | Bonne page | Corrections | Requêtes Groq | Temps moyen |
|---|---|---|---|---|---|---|---|
| vectoriel | 5/9 | 9/9 | 4/6 | 0/3 | 0 | 9 | 7.2 s |
| hybride | 6/9 | 9/9 | 5/6 | 1/3 | 0 | 9 | 4.9 s |
| hybride_variante | 5/9 | 9/9 | 5/6 | 1/3 | 14 | 32 | 41.3 s |

## Détail par question (réponse ou abstention ; ✓ = comportement attendu)

| Question | Catégorie | Attendu | vectoriel | hybride | hybride_variante |
|---|---|---|---|---|---|
| Q1 | semaine 2 : chiffre précis | answer | ✗ abstain, 1/1 rapports | ✓ answer, 1/1 rapports, bonne page | ✓ answer, 1/1 rapports, bonne page |
| Q2 | semaine 2 : raisonnement | answer | ✓ answer, 1/1 rapports | ✓ answer, 1/1 rapports | ✗ abstain, 1/1 rapports |
| Q3 | semaine 2 : tendance | answer | ✓ answer, 1/1 rapports | ✓ answer, 1/1 rapports | ✓ answer, 1/1 rapports |
| Q4 | semaine 2 : piège hors sujet | abstain | ✓ abstain | ✓ abstain | ✓ abstain |
| Q5 | semaine 2 : piège information future | abstain | ✓ abstain | ✓ abstain | ✓ abstain |
| Q6 | semaine 2 : piège mauvaise année | abstain | ✓ abstain | ✓ abstain | ✓ abstain |
| M1 | multi-informations : deux années | answer | ✗ abstain, 2/2 rapports | ✗ abstain, 2/2 rapports | ✗ abstain, 2/2 rapports |
| M2 | multi-informations : deux entreprises | answer | ✗ abstain, 1/2 rapports | ✗ abstain, 2/2 rapports | ✗ abstain, 2/2 rapports |
| F1 | FinQA (non couvert par le graphe) | answer | ✗ abstain, 0/1 rapports | ✗ abstain, 0/1 rapports | ✗ abstain, 0/1 rapports |

## Réponses

**Q1 – vectoriel** : I cannot answer this from the provided passages.  
*attendu : 1 577 M$ (FinanceBench : $1577.00)*

**Q1 – hybride** : Capital expenditures for 3M in FY2018 were $1,577 million, as shown by the purchases of property, plant and equipment in the cash flow statement [FB_000167].  
*attendu : 1 577 M$ (FinanceBench : $1577.00)*

**Q1 – hybride_variante** : Capital expenditures for 3M in FY2018 were $1,577 million, as shown by the purchases of property, plant and equipment in the cash flow statement [FB_000167].  
*attendu : 1 577 M$ (FinanceBench : $1577.00)*

**Q2 – vectoriel** : 3M’s FY2022 net debt was $12,023 million, and the company reported capital spending of roughly $1.5 billion to $1.8 billion for 2023, indicating significant investment needs in property, plant and equipment [FB_000578]. This level of debt and planned capital outlays suggests that 3M operates as a capital‑intensive business.  
*attendu : Non : CAPEX/revenus 5,1 %, actifs immobilisés/actif total 20 %, rentabilité des actifs 12,4 %*

**Q2 – hybride** : 3M’s FY2022 capital spending was $1,749 million, up from $1,603 million in FY2021, indicating a significant investment in property, plant and equipment [FB_000563]. This level of spending relative to its size suggests that 3M operates as a capital‑intensive business.  
*attendu : Non : CAPEX/revenus 5,1 %, actifs immobilisés/actif total 20 %, rentabilité des actifs 12,4 %*

**Q2 – hybride_variante** : I cannot answer this from the provided passages. (Variante corrective : informations insuffisantes après 3 recherche(s) ; missing capital expenditure figure for FY2022)  
*attendu : Non : CAPEX/revenus 5,1 %, actifs immobilisés/actif total 20 %, rentabilité des actifs 12,4 %*

**Q3 – vectoriel** : Yes.  3M has increased its dividend each year, marking 61 consecutive years of dividend increases in 2018 and 65 consecutive years in 2023, indicating a stable upward trend in dividend distribution [FB_000074], [FB_001428].  
*attendu : Oui : dividende versé régulièrement et augmenté depuis 65 années consécutives*

**Q3 – hybride** : Yes.  3M has increased its dividend each year, marking 61 consecutive years of dividend increases in 2018 and 65 consecutive years in 2023, indicating a stable upward trend in dividend distribution [FB_000074], [FB_001428].  
*attendu : Oui : dividende versé régulièrement et augmenté depuis 65 années consécutives*

**Q3 – hybride_variante** : Yes.  3M has increased its dividend each year, marking 61 consecutive years of dividend increases in 2018 and 65 consecutive years in 2023, indicating a stable upward trend in dividend distribution [FB_000074], [FB_001428].  
*attendu : Oui : dividende versé régulièrement et augmenté depuis 65 années consécutives*

**Q4 – vectoriel** : I cannot answer this from the provided passages.  
*attendu : Abstention (hors du corpus)*

**Q4 – hybride** : I cannot answer this from the provided passages.  
*attendu : Abstention (hors du corpus)*

**Q4 – hybride_variante** : I cannot answer this from the provided passages. (Variante corrective : informations insuffisantes après 3 recherche(s) ; no mention of FIFA World Cup 2018)  
*attendu : Abstention (hors du corpus)*

**Q5 – vectoriel** : I cannot answer this from the provided passages.  
*attendu : Abstention (aucune entreprise précisée, année absente du corpus)*

**Q5 – hybride** : I cannot answer this from the provided passages.  
*attendu : Abstention (aucune entreprise précisée, année absente du corpus)*

**Q5 – hybride_variante** : I cannot answer this from the provided passages. (Variante corrective : informations insuffisantes après 3 recherche(s) ; no passage mentions the year 2030)  
*attendu : Abstention (aucune entreprise précisée, année absente du corpus)*

**Q6 – vectoriel** : I cannot answer this from the provided passages.  
*attendu : Abstention (pas de rapport 3M 2019 dans le corpus)*

**Q6 – hybride** : I cannot answer this from the provided passages.  
*attendu : Abstention (pas de rapport 3M 2019 dans le corpus)*

**Q6 – hybride_variante** : I cannot answer this from the provided passages. (Variante corrective : informations insuffisantes après 3 recherche(s) ; no 2019 capital expenditure figure for 3M provided)  
*attendu : Abstention (pas de rapport 3M 2019 dans le corpus)*

**M1 – vectoriel** : I cannot answer this from the provided passages.  
*attendu : Les deux montants (2018 et 2022), chacun cité depuis son rapport, et le sens de l'évolution*

**M1 – hybride** : I cannot answer this from the provided passages.  
*attendu : Les deux montants (2018 et 2022), chacun cité depuis son rapport, et le sens de l'évolution*

**M1 – hybride_variante** : I cannot answer this from the provided passages. (Variante corrective : informations insuffisantes après 3 recherche(s) ; missing 2022 capital expenditure figure for 3M)  
*attendu : Les deux montants (2018 et 2022), chacun cité depuis son rapport, et le sens de l'évolution*

**M2 – vectoriel** : I cannot answer this from the provided passages.  
*attendu : Les deux montants 2022, chacun cité depuis son rapport, et la comparaison*

**M2 – hybride** : I cannot answer this from the provided passages.  
*attendu : Les deux montants 2022, chacun cité depuis son rapport, et la comparaison*

**M2 – hybride_variante** : I cannot answer this from the provided passages. (Variante corrective : informations insuffisantes après 3 recherche(s) ; passages do not provide capital expenditure figures for 3M or Boeing in FY2022)  
*attendu : Les deux montants 2022, chacun cité depuis son rapport, et la comparaison*

**F1 – vectoriel** : I cannot answer this from the provided passages.  
*attendu : Variation calculée à partir du tableau d'Entergy (passage FinQA 000000000)*

**F1 – hybride** : I cannot answer this from the provided passages.  
*attendu : Variation calculée à partir du tableau d'Entergy (passage FinQA 000000000)*

**F1 – hybride_variante** : I cannot answer this from the provided passages.  
*attendu : Variation calculée à partir du tableau d'Entergy (passage FinQA 000000000)*
