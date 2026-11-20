# Diagnostic des échecs résiduels du moteur de zoom

## 1. Décision de compétence sur S1 (physique seul) : précision par indice de pas

S1 = 2 pas de référence : pas 1 = ARITHMETIC, pas 2 = LOOKUP.

| modèle | graine | pas 1 | pas 2 | prédit au pas 1 | prédit au pas 2 |
|---|---|---|---|---|---|
| Z0 | 1 | 1.00 | 1.00 | {ARITHMETIC=35} | {LOOKUP=35} |
| Z0 | 2 | 1.00 | 1.00 | {ARITHMETIC=35} | {LOOKUP=35} |
| Z0 | 3 | 1.00 | 1.00 | {ARITHMETIC=35} | {LOOKUP=35} |
| Z2 | 1 | 1.00 | 1.00 | {ARITHMETIC=35} | {LOOKUP=35} |
| Z2 | 2 | 1.00 | 1.00 | {ARITHMETIC=35} | {LOOKUP=35} |
| Z2 | 3 | 0.17 | 1.00 | {ARITHMETIC=6, LOOKUP=29} | {LOOKUP=35} |
| Z0-p0 | 1 | 0.00 | 1.00 | {COMPARISON=31, LOOKUP=4} | {LOOKUP=35} |
| Z0-p0 | 2 | 0.00 | 1.00 | {LOOKUP=35} | {LOOKUP=35} |
| Z0-p0 | 3 | 0.00 | 1.00 | {COMPARISON=26, LOOKUP=9} | {LOOKUP=35} |

## 2. Hypothèse : les jetons jamais vus en raisonnement perturbent la lecture. Test SANS réentraînement : les traiter comme anonymisés (même traitement que le masquage d'identité de l'entraînement)

| modèle | graine | S1 libre | S1 structure | S1 opération | NATIVE opération | NATIVE libre | NATIVE structure |
|---|---|---|---|---|---|---|---|
| Z0 (référence) | 1 | 1.00 | 1.00 | 1.00 | 0.69 | 0.50 | 0.80 |
| Z0 (non familiers anonymisés) | 1 | 1.00 | 1.00 | 1.00 | 0.68 | 0.50 | 0.80 |
| Z0 (référence) | 2 | 1.00 | 1.00 | 1.00 | 0.67 | 0.50 | 0.80 |
| Z0 (non familiers anonymisés) | 2 | 1.00 | 1.00 | 1.00 | 0.67 | 0.50 | 0.80 |
| Z0 (référence) | 3 | 1.00 | 1.00 | 1.00 | 0.69 | 0.50 | 0.80 |
| Z0 (non familiers anonymisés) | 3 | 1.00 | 1.00 | 1.00 | 0.69 | 0.50 | 0.80 |
| Z2 (référence) | 1 | 1.00 | 1.00 | 1.00 | 0.67 | 0.50 | 0.80 |
| Z2 (non familiers anonymisés) | 1 | 1.00 | 1.00 | 1.00 | 0.67 | 0.50 | 0.80 |
| Z2 (référence) | 2 | 1.00 | 1.00 | 1.00 | 0.67 | 0.50 | 0.80 |
| Z2 (non familiers anonymisés) | 2 | 1.00 | 1.00 | 1.00 | 0.67 | 0.50 | 0.80 |
| Z2 (référence) | 3 | 0.17 | 0.59 | 1.00 | 0.62 | 0.29 | 0.66 |
| Z2 (non familiers anonymisés) | 3 | 0.80 | 0.90 | 1.00 | 0.67 | 0.42 | 0.72 |

## 2b. TEMPORAL_NATIVE par profondeur et par opération attendue (Z0, ontologie correcte)

| graine | sous-ensemble | n | opération | structure | argument B | libre |
|---|---|---|---|---|---|---|
| 1 | chaîne 1 + distracteur modificateur, op ADD | 10 | 1.00 | 1.00 | 1.00 | 1.00 |
| 1 | chaîne 1 + distracteur modificateur, op SUB | 4 | 1.00 | 1.00 | 1.00 | 1.00 |
| 1 | chaîne 1, op ADD | 23 | 1.00 | 1.00 | 1.00 | 1.00 |
| 1 | chaîne 1, op SUB | 13 | 1.00 | 1.00 | 1.00 | 1.00 |
| 1 | chaîne 2 + distracteur modificateur, op ADD | 11 | 0.50 | 0.67 | 0.67 | 0.00 |
| 1 | chaîne 2 + distracteur modificateur, op SUB | 5 | 0.60 | 0.67 | 0.67 | 0.00 |
| 1 | chaîne 2, op ADD | 21 | 0.50 | 0.67 | 0.67 | 0.00 |
| 1 | chaîne 2, op SUB | 13 | 0.58 | 0.67 | 0.67 | 0.00 |
| 2 | chaîne 1 + distracteur modificateur, op ADD | 10 | 1.00 | 1.00 | 1.00 | 1.00 |
| 2 | chaîne 1 + distracteur modificateur, op SUB | 4 | 1.00 | 1.00 | 1.00 | 1.00 |
| 2 | chaîne 1, op ADD | 23 | 1.00 | 1.00 | 1.00 | 1.00 |
| 2 | chaîne 1, op SUB | 13 | 1.00 | 1.00 | 1.00 | 1.00 |
| 2 | chaîne 2 + distracteur modificateur, op ADD | 11 | 0.50 | 0.67 | 0.67 | 0.00 |
| 2 | chaîne 2 + distracteur modificateur, op SUB | 5 | 0.50 | 0.67 | 0.67 | 0.00 |
| 2 | chaîne 2, op ADD | 21 | 0.50 | 0.67 | 0.67 | 0.00 |
| 2 | chaîne 2, op SUB | 13 | 0.50 | 0.67 | 0.67 | 0.00 |
| 3 | chaîne 1 + distracteur modificateur, op ADD | 10 | 1.00 | 1.00 | 1.00 | 1.00 |
| 3 | chaîne 1 + distracteur modificateur, op SUB | 4 | 1.00 | 1.00 | 1.00 | 1.00 |
| 3 | chaîne 1, op ADD | 23 | 1.00 | 1.00 | 1.00 | 1.00 |
| 3 | chaîne 1, op SUB | 13 | 1.00 | 1.00 | 1.00 | 1.00 |
| 3 | chaîne 2 + distracteur modificateur, op ADD | 11 | 0.64 | 0.67 | 0.67 | 0.00 |
| 3 | chaîne 2 + distracteur modificateur, op SUB | 5 | 0.50 | 0.67 | 0.67 | 0.00 |
| 3 | chaîne 2, op ADD | 21 | 0.52 | 0.67 | 0.67 | 0.00 |
| 3 | chaîne 2, op SUB | 13 | 0.50 | 0.67 | 0.67 | 0.00 |

## 3. Régime principal : réussite par famille (IID), Z0 (anonymisation 0,5) contre Z0-p0

| modèle | graine | EXPLICIT | IMPLICIT_PHYS | IMPLICIT_TEMP | NESTED | NO_COMPUTE |
|---|---|---|---|---|---|---|

## 4. COMPOSITIONAL (régime principal) : étages par indice de pas (forçage)

| modèle | graine | pas | n | argument A | argument B | compétence | opération |
|---|---|---|---|---|---|---|---|
