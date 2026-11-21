# Fiabiliser l'apprentissage de la pertinence relationnelle — résultats (critères pré-enregistrés : RELATIONAL_RELIABILITY_PREREGISTRATION.md, amendement 1)

SS2 = (i) arrêt exact ≥ 0,80 poolé sur G-2a..G-9 dans chaque domaine, aucune famille < 0,50, G-1 e2e ≥ 0,95 ; (ii) arrêt exact ≥ 0,70 sur chacune de H-1..H-6 dans chaque domaine ; (iii) S1 ≥ 0,90, IID physique ≥ 0,97, NO_COMPUTE ≥ 0,90, CONTROL_LOOKUP ≥ 0,90. « G seul » = (i) + (iii).

## Taux de graines satisfaisant tous les critères

| bras | graines | SS2 (G + H + non-régression) | taux SS2 (Wilson 95 %) | G seul | taux G seul | score G moy ± éc.-type (min–max) | score H moy ± éc.-type (min–max) | bimodalité (part hors [0,2 ; 0,8]) |
|---|---|---|---|---|---|---|---|---|
| A2 | 10 | 0 | 0.00 (0.00–0.28) | 0 | 0.00 (0.00–0.28) | 0.00 ± 0.00 (0.00–0.00) | 0.08 ± 0.00 (0.07–0.08) | 1.00 |
| B2 | 10 | 0 | 0.00 (0.00–0.28) | 0 | 0.00 (0.00–0.28) | 0.03 ± 0.09 (0.00–0.28) | 0.11 ± 0.08 (0.08–0.35) | 0.90 |
| C | 10 | 3 | 0.30 (0.11–0.60) | 3 | 0.30 (0.11–0.60) | 1.00 ± 0.01 (0.98–1.00) | 0.98 ± 0.02 (0.92–1.00) | 1.00 |
| D | 10 | 8 | 0.80 (0.49–0.94) | 8 | 0.80 (0.49–0.94) | 1.00 ± 0.00 (1.00–1.00) | 1.00 ± 0.01 (0.98–1.00) | 1.00 |
| E | 10 | 5 | 0.50 (0.24–0.76) | 5 | 0.50 (0.24–0.76) | 1.00 ± 0.00 (1.00–1.00) | 0.99 ± 0.01 (0.98–1.00) | 1.00 |
| Cp | 10 | 8 | 0.80 (0.49–0.94) | 9 | 0.90 (0.60–0.98) | 0.97 ± 0.09 (0.71–1.00) | 0.92 ± 0.18 (0.42–1.00) | 0.90 |
| B3 | 10 | 0 | 0.00 (0.00–0.28) | 0 | 0.00 (0.00–0.28) | 0.02 ± 0.03 (0.00–0.09) | 0.08 ± 0.01 (0.07–0.12) | 1.00 |
| F1 | 10 | 7 | 0.70 (0.40–0.89) | 7 | 0.70 (0.40–0.89) | 0.95 ± 0.16 (0.50–1.00) | 0.94 ± 0.16 (0.49–1.00) | 0.90 |
| DX | 10 | 8 | 0.80 (0.49–0.94) | 9 | 0.90 (0.60–0.98) | 0.95 ± 0.16 (0.50–1.00) | 0.94 ± 0.16 (0.50–1.00) | 0.90 |
| DXT | 10 | 9 | 0.90 (0.60–0.98) | 10 | 1.00 (0.72–1.00) | 1.00 ± 0.01 (0.98–1.00) | 0.99 ± 0.03 (0.91–1.00) | 1.00 |
| F2 | 10 | 8 | 0.80 (0.49–0.94) | 9 | 0.90 (0.60–0.98) | 0.99 ± 0.04 (0.89–1.00) | 0.98 ± 0.02 (0.94–1.00) | 1.00 |

## Détail par graine (score G = arrêt exact moyen G-2a..G-9 ; score H = arrêt exact moyen H-1..H-6 ; critères en échec)

| bras | graine | validation structurelle (e2e) | score G | score H | SS2 | critères en échec |
|---|---|---|---|---|---|---|
| A2 | 1 | 0.06 | 0.00 | 0.08 | non | G-arrêt PHYS, G-2a <0,5 PHYS, G-2b <0,5 PHYS, G-3 <0,5 PHYS, G-4 <0,5 PHYS, G-5 <0,5 PHYS, G-7 <0,5 PHYS, G-8 <0,5 PHYS, G-9 <0,5 PHYS, G-arrêt TEMP_NATIVE, G-2a <0,5 TEMP_NATIVE, G-2b <0,5 TEMP_NATIVE, G-3 <0,5 TEMP_NATIVE, G-4 <0,5 TEMP_NATIVE, G-5 <0,5 TEMP_NATIVE, G-7 <0,5 TEMP_NATIVE, G-8 <0,5 TEMP_NATIVE, G-9 <0,5 TEMP_NATIVE, H-1 PHYS, H-2 PHYS, H-3 PHYS, H-4 PHYS, H-5 PHYS, H-6 PHYS, H-1 TEMP_NATIVE, H-2 TEMP_NATIVE, H-3 TEMP_NATIVE, H-4 TEMP_NATIVE, H-5 TEMP_NATIVE, H-6 TEMP_NATIVE |
| A2 | 2 | 0.06 | 0.00 | 0.08 | non | G-arrêt PHYS, G-2a <0,5 PHYS, G-2b <0,5 PHYS, G-3 <0,5 PHYS, G-4 <0,5 PHYS, G-5 <0,5 PHYS, G-7 <0,5 PHYS, G-8 <0,5 PHYS, G-9 <0,5 PHYS, G-arrêt TEMP_NATIVE, G-2a <0,5 TEMP_NATIVE, G-2b <0,5 TEMP_NATIVE, G-3 <0,5 TEMP_NATIVE, G-4 <0,5 TEMP_NATIVE, G-5 <0,5 TEMP_NATIVE, G-7 <0,5 TEMP_NATIVE, G-8 <0,5 TEMP_NATIVE, G-9 <0,5 TEMP_NATIVE, H-1 PHYS, H-2 PHYS, H-3 PHYS, H-4 PHYS, H-5 PHYS, H-6 PHYS, H-1 TEMP_NATIVE, H-2 TEMP_NATIVE, H-3 TEMP_NATIVE, H-4 TEMP_NATIVE, H-5 TEMP_NATIVE, H-6 TEMP_NATIVE |
| A2 | 3 | 0.03 | 0.00 | 0.08 | non | G-arrêt PHYS, G-2a <0,5 PHYS, G-2b <0,5 PHYS, G-3 <0,5 PHYS, G-4 <0,5 PHYS, G-5 <0,5 PHYS, G-7 <0,5 PHYS, G-8 <0,5 PHYS, G-9 <0,5 PHYS, G-arrêt TEMP_NATIVE, G-2a <0,5 TEMP_NATIVE, G-2b <0,5 TEMP_NATIVE, G-3 <0,5 TEMP_NATIVE, G-4 <0,5 TEMP_NATIVE, G-5 <0,5 TEMP_NATIVE, G-7 <0,5 TEMP_NATIVE, G-8 <0,5 TEMP_NATIVE, G-9 <0,5 TEMP_NATIVE, G-1 e2e TEMP_NATIVE, H-1 PHYS, H-2 PHYS, H-3 PHYS, H-4 PHYS, H-5 PHYS, H-6 PHYS, H-1 TEMP_NATIVE, H-2 TEMP_NATIVE, H-3 TEMP_NATIVE, H-4 TEMP_NATIVE, H-5 TEMP_NATIVE, H-6 TEMP_NATIVE |
| A2 | 4 | 0.06 | 0.00 | 0.08 | non | G-arrêt PHYS, G-2a <0,5 PHYS, G-2b <0,5 PHYS, G-3 <0,5 PHYS, G-4 <0,5 PHYS, G-5 <0,5 PHYS, G-7 <0,5 PHYS, G-8 <0,5 PHYS, G-9 <0,5 PHYS, G-arrêt TEMP_NATIVE, G-2a <0,5 TEMP_NATIVE, G-2b <0,5 TEMP_NATIVE, G-3 <0,5 TEMP_NATIVE, G-4 <0,5 TEMP_NATIVE, G-5 <0,5 TEMP_NATIVE, G-7 <0,5 TEMP_NATIVE, G-8 <0,5 TEMP_NATIVE, G-9 <0,5 TEMP_NATIVE, H-1 PHYS, H-2 PHYS, H-3 PHYS, H-4 PHYS, H-5 PHYS, H-6 PHYS, H-1 TEMP_NATIVE, H-2 TEMP_NATIVE, H-3 TEMP_NATIVE, H-4 TEMP_NATIVE, H-5 TEMP_NATIVE, H-6 TEMP_NATIVE |
| A2 | 5 | 0.06 | 0.00 | 0.08 | non | G-arrêt PHYS, G-2a <0,5 PHYS, G-2b <0,5 PHYS, G-3 <0,5 PHYS, G-4 <0,5 PHYS, G-5 <0,5 PHYS, G-7 <0,5 PHYS, G-8 <0,5 PHYS, G-9 <0,5 PHYS, G-arrêt TEMP_NATIVE, G-2a <0,5 TEMP_NATIVE, G-2b <0,5 TEMP_NATIVE, G-3 <0,5 TEMP_NATIVE, G-4 <0,5 TEMP_NATIVE, G-5 <0,5 TEMP_NATIVE, G-7 <0,5 TEMP_NATIVE, G-8 <0,5 TEMP_NATIVE, G-9 <0,5 TEMP_NATIVE, H-1 PHYS, H-2 PHYS, H-3 PHYS, H-4 PHYS, H-5 PHYS, H-6 PHYS, H-1 TEMP_NATIVE, H-2 TEMP_NATIVE, H-3 TEMP_NATIVE, H-4 TEMP_NATIVE, H-5 TEMP_NATIVE, H-6 TEMP_NATIVE |
| A2 | 6 | 0.06 | 0.00 | 0.08 | non | G-arrêt PHYS, G-2a <0,5 PHYS, G-2b <0,5 PHYS, G-3 <0,5 PHYS, G-4 <0,5 PHYS, G-5 <0,5 PHYS, G-7 <0,5 PHYS, G-8 <0,5 PHYS, G-9 <0,5 PHYS, G-arrêt TEMP_NATIVE, G-2a <0,5 TEMP_NATIVE, G-2b <0,5 TEMP_NATIVE, G-3 <0,5 TEMP_NATIVE, G-4 <0,5 TEMP_NATIVE, G-5 <0,5 TEMP_NATIVE, G-7 <0,5 TEMP_NATIVE, G-8 <0,5 TEMP_NATIVE, G-9 <0,5 TEMP_NATIVE, H-1 PHYS, H-2 PHYS, H-3 PHYS, H-4 PHYS, H-5 PHYS, H-6 PHYS, H-1 TEMP_NATIVE, H-2 TEMP_NATIVE, H-3 TEMP_NATIVE, H-4 TEMP_NATIVE, H-5 TEMP_NATIVE, H-6 TEMP_NATIVE |
| A2 | 7 | 0.00 | 0.00 | 0.08 | non | G-arrêt PHYS, G-2a <0,5 PHYS, G-2b <0,5 PHYS, G-3 <0,5 PHYS, G-4 <0,5 PHYS, G-5 <0,5 PHYS, G-7 <0,5 PHYS, G-8 <0,5 PHYS, G-9 <0,5 PHYS, G-1 e2e PHYS, G-arrêt TEMP_NATIVE, G-2a <0,5 TEMP_NATIVE, G-2b <0,5 TEMP_NATIVE, G-3 <0,5 TEMP_NATIVE, G-4 <0,5 TEMP_NATIVE, G-5 <0,5 TEMP_NATIVE, G-7 <0,5 TEMP_NATIVE, G-8 <0,5 TEMP_NATIVE, G-9 <0,5 TEMP_NATIVE, G-1 e2e TEMP_NATIVE, H-1 PHYS, H-2 PHYS, H-3 PHYS, H-4 PHYS, H-5 PHYS, H-6 PHYS, H-1 TEMP_NATIVE, H-2 TEMP_NATIVE, H-3 TEMP_NATIVE, H-4 TEMP_NATIVE, H-5 TEMP_NATIVE, H-6 TEMP_NATIVE |
| A2 | 8 | 0.01 | 0.00 | 0.07 | non | G-arrêt PHYS, G-2a <0,5 PHYS, G-2b <0,5 PHYS, G-3 <0,5 PHYS, G-4 <0,5 PHYS, G-5 <0,5 PHYS, G-7 <0,5 PHYS, G-8 <0,5 PHYS, G-9 <0,5 PHYS, G-1 e2e PHYS, G-arrêt TEMP_NATIVE, G-2a <0,5 TEMP_NATIVE, G-2b <0,5 TEMP_NATIVE, G-3 <0,5 TEMP_NATIVE, G-4 <0,5 TEMP_NATIVE, G-5 <0,5 TEMP_NATIVE, G-7 <0,5 TEMP_NATIVE, G-8 <0,5 TEMP_NATIVE, G-9 <0,5 TEMP_NATIVE, G-1 e2e TEMP_NATIVE, H-1 PHYS, H-2 PHYS, H-3 PHYS, H-4 PHYS, H-5 PHYS, H-6 PHYS, H-1 TEMP_NATIVE, H-2 TEMP_NATIVE, H-3 TEMP_NATIVE, H-4 TEMP_NATIVE, H-5 TEMP_NATIVE, H-6 TEMP_NATIVE |
| A2 | 9 | 0.06 | 0.00 | 0.08 | non | G-arrêt PHYS, G-2a <0,5 PHYS, G-2b <0,5 PHYS, G-3 <0,5 PHYS, G-4 <0,5 PHYS, G-5 <0,5 PHYS, G-7 <0,5 PHYS, G-8 <0,5 PHYS, G-9 <0,5 PHYS, G-arrêt TEMP_NATIVE, G-2a <0,5 TEMP_NATIVE, G-2b <0,5 TEMP_NATIVE, G-3 <0,5 TEMP_NATIVE, G-4 <0,5 TEMP_NATIVE, G-5 <0,5 TEMP_NATIVE, G-7 <0,5 TEMP_NATIVE, G-8 <0,5 TEMP_NATIVE, G-9 <0,5 TEMP_NATIVE, H-1 PHYS, H-2 PHYS, H-3 PHYS, H-4 PHYS, H-5 PHYS, H-6 PHYS, H-1 TEMP_NATIVE, H-2 TEMP_NATIVE, H-3 TEMP_NATIVE, H-4 TEMP_NATIVE, H-5 TEMP_NATIVE, H-6 TEMP_NATIVE |
| A2 | 10 | 0.06 | 0.00 | 0.08 | non | G-arrêt PHYS, G-2a <0,5 PHYS, G-2b <0,5 PHYS, G-3 <0,5 PHYS, G-4 <0,5 PHYS, G-5 <0,5 PHYS, G-7 <0,5 PHYS, G-8 <0,5 PHYS, G-9 <0,5 PHYS, G-arrêt TEMP_NATIVE, G-2a <0,5 TEMP_NATIVE, G-2b <0,5 TEMP_NATIVE, G-3 <0,5 TEMP_NATIVE, G-4 <0,5 TEMP_NATIVE, G-5 <0,5 TEMP_NATIVE, G-7 <0,5 TEMP_NATIVE, G-8 <0,5 TEMP_NATIVE, G-9 <0,5 TEMP_NATIVE, H-1 PHYS, H-2 PHYS, H-3 PHYS, H-4 PHYS, H-5 PHYS, H-6 PHYS, H-1 TEMP_NATIVE, H-2 TEMP_NATIVE, H-3 TEMP_NATIVE, H-4 TEMP_NATIVE, H-5 TEMP_NATIVE, H-6 TEMP_NATIVE |
| B2 | 1 | 0.06 | 0.00 | 0.08 | non | G-arrêt PHYS, G-2a <0,5 PHYS, G-2b <0,5 PHYS, G-3 <0,5 PHYS, G-4 <0,5 PHYS, G-5 <0,5 PHYS, G-7 <0,5 PHYS, G-8 <0,5 PHYS, G-9 <0,5 PHYS, G-arrêt TEMP_NATIVE, G-2a <0,5 TEMP_NATIVE, G-2b <0,5 TEMP_NATIVE, G-3 <0,5 TEMP_NATIVE, G-4 <0,5 TEMP_NATIVE, G-5 <0,5 TEMP_NATIVE, G-7 <0,5 TEMP_NATIVE, G-8 <0,5 TEMP_NATIVE, G-9 <0,5 TEMP_NATIVE, H-1 PHYS, H-2 PHYS, H-3 PHYS, H-4 PHYS, H-5 PHYS, H-6 PHYS, H-1 TEMP_NATIVE, H-2 TEMP_NATIVE, H-3 TEMP_NATIVE, H-4 TEMP_NATIVE, H-5 TEMP_NATIVE, H-6 TEMP_NATIVE |
| B2 | 2 | 0.28 | 0.28 | 0.35 | non | G-arrêt PHYS, G-2a <0,5 PHYS, G-4 <0,5 PHYS, G-9 <0,5 PHYS, G-arrêt TEMP_NATIVE, G-2a <0,5 TEMP_NATIVE, G-2b <0,5 TEMP_NATIVE, G-3 <0,5 TEMP_NATIVE, G-4 <0,5 TEMP_NATIVE, G-5 <0,5 TEMP_NATIVE, G-7 <0,5 TEMP_NATIVE, G-8 <0,5 TEMP_NATIVE, G-9 <0,5 TEMP_NATIVE, H-1 PHYS, H-3 PHYS, H-6 PHYS, H-1 TEMP_NATIVE, H-2 TEMP_NATIVE, H-3 TEMP_NATIVE, H-4 TEMP_NATIVE, H-5 TEMP_NATIVE, H-6 TEMP_NATIVE |
| B2 | 3 | 0.06 | 0.00 | 0.08 | non | G-arrêt PHYS, G-2a <0,5 PHYS, G-2b <0,5 PHYS, G-3 <0,5 PHYS, G-4 <0,5 PHYS, G-5 <0,5 PHYS, G-7 <0,5 PHYS, G-8 <0,5 PHYS, G-9 <0,5 PHYS, G-arrêt TEMP_NATIVE, G-2a <0,5 TEMP_NATIVE, G-2b <0,5 TEMP_NATIVE, G-3 <0,5 TEMP_NATIVE, G-4 <0,5 TEMP_NATIVE, G-5 <0,5 TEMP_NATIVE, G-7 <0,5 TEMP_NATIVE, G-8 <0,5 TEMP_NATIVE, G-9 <0,5 TEMP_NATIVE, NO_COMPUTE.free, H-1 PHYS, H-2 PHYS, H-3 PHYS, H-4 PHYS, H-5 PHYS, H-6 PHYS, H-1 TEMP_NATIVE, H-2 TEMP_NATIVE, H-3 TEMP_NATIVE, H-4 TEMP_NATIVE, H-5 TEMP_NATIVE, H-6 TEMP_NATIVE |
| B2 | 4 | 0.06 | 0.00 | 0.08 | non | G-arrêt PHYS, G-2a <0,5 PHYS, G-2b <0,5 PHYS, G-3 <0,5 PHYS, G-4 <0,5 PHYS, G-5 <0,5 PHYS, G-7 <0,5 PHYS, G-8 <0,5 PHYS, G-9 <0,5 PHYS, G-arrêt TEMP_NATIVE, G-2a <0,5 TEMP_NATIVE, G-2b <0,5 TEMP_NATIVE, G-3 <0,5 TEMP_NATIVE, G-4 <0,5 TEMP_NATIVE, G-5 <0,5 TEMP_NATIVE, G-7 <0,5 TEMP_NATIVE, G-8 <0,5 TEMP_NATIVE, G-9 <0,5 TEMP_NATIVE, H-1 PHYS, H-2 PHYS, H-3 PHYS, H-4 PHYS, H-5 PHYS, H-6 PHYS, H-1 TEMP_NATIVE, H-2 TEMP_NATIVE, H-3 TEMP_NATIVE, H-4 TEMP_NATIVE, H-5 TEMP_NATIVE, H-6 TEMP_NATIVE |
| B2 | 5 | 0.06 | 0.00 | 0.08 | non | G-arrêt PHYS, G-2a <0,5 PHYS, G-2b <0,5 PHYS, G-3 <0,5 PHYS, G-4 <0,5 PHYS, G-5 <0,5 PHYS, G-7 <0,5 PHYS, G-8 <0,5 PHYS, G-9 <0,5 PHYS, G-arrêt TEMP_NATIVE, G-2a <0,5 TEMP_NATIVE, G-2b <0,5 TEMP_NATIVE, G-3 <0,5 TEMP_NATIVE, G-4 <0,5 TEMP_NATIVE, G-5 <0,5 TEMP_NATIVE, G-7 <0,5 TEMP_NATIVE, G-8 <0,5 TEMP_NATIVE, G-9 <0,5 TEMP_NATIVE, NO_COMPUTE.free, H-1 PHYS, H-2 PHYS, H-3 PHYS, H-4 PHYS, H-5 PHYS, H-6 PHYS, H-1 TEMP_NATIVE, H-2 TEMP_NATIVE, H-3 TEMP_NATIVE, H-4 TEMP_NATIVE, H-5 TEMP_NATIVE, H-6 TEMP_NATIVE |
| B2 | 6 | 0.06 | 0.00 | 0.08 | non | G-arrêt PHYS, G-2a <0,5 PHYS, G-2b <0,5 PHYS, G-3 <0,5 PHYS, G-4 <0,5 PHYS, G-5 <0,5 PHYS, G-7 <0,5 PHYS, G-8 <0,5 PHYS, G-9 <0,5 PHYS, G-arrêt TEMP_NATIVE, G-2a <0,5 TEMP_NATIVE, G-2b <0,5 TEMP_NATIVE, G-3 <0,5 TEMP_NATIVE, G-4 <0,5 TEMP_NATIVE, G-5 <0,5 TEMP_NATIVE, G-7 <0,5 TEMP_NATIVE, G-8 <0,5 TEMP_NATIVE, G-9 <0,5 TEMP_NATIVE, H-1 PHYS, H-2 PHYS, H-3 PHYS, H-4 PHYS, H-5 PHYS, H-6 PHYS, H-1 TEMP_NATIVE, H-2 TEMP_NATIVE, H-3 TEMP_NATIVE, H-4 TEMP_NATIVE, H-5 TEMP_NATIVE, H-6 TEMP_NATIVE |
| B2 | 7 | 0.06 | 0.00 | 0.08 | non | G-arrêt PHYS, G-2a <0,5 PHYS, G-2b <0,5 PHYS, G-3 <0,5 PHYS, G-4 <0,5 PHYS, G-5 <0,5 PHYS, G-7 <0,5 PHYS, G-8 <0,5 PHYS, G-9 <0,5 PHYS, G-1 e2e PHYS, G-arrêt TEMP_NATIVE, G-2a <0,5 TEMP_NATIVE, G-2b <0,5 TEMP_NATIVE, G-3 <0,5 TEMP_NATIVE, G-4 <0,5 TEMP_NATIVE, G-5 <0,5 TEMP_NATIVE, G-7 <0,5 TEMP_NATIVE, G-8 <0,5 TEMP_NATIVE, G-9 <0,5 TEMP_NATIVE, G-1 e2e TEMP_NATIVE, H-1 PHYS, H-2 PHYS, H-3 PHYS, H-4 PHYS, H-5 PHYS, H-6 PHYS, H-1 TEMP_NATIVE, H-2 TEMP_NATIVE, H-3 TEMP_NATIVE, H-4 TEMP_NATIVE, H-5 TEMP_NATIVE, H-6 TEMP_NATIVE |
| B2 | 8 | 0.06 | 0.00 | 0.08 | non | G-arrêt PHYS, G-2a <0,5 PHYS, G-2b <0,5 PHYS, G-3 <0,5 PHYS, G-4 <0,5 PHYS, G-5 <0,5 PHYS, G-7 <0,5 PHYS, G-8 <0,5 PHYS, G-9 <0,5 PHYS, G-arrêt TEMP_NATIVE, G-2a <0,5 TEMP_NATIVE, G-2b <0,5 TEMP_NATIVE, G-3 <0,5 TEMP_NATIVE, G-4 <0,5 TEMP_NATIVE, G-5 <0,5 TEMP_NATIVE, G-7 <0,5 TEMP_NATIVE, G-8 <0,5 TEMP_NATIVE, G-9 <0,5 TEMP_NATIVE, H-1 PHYS, H-2 PHYS, H-3 PHYS, H-4 PHYS, H-5 PHYS, H-6 PHYS, H-1 TEMP_NATIVE, H-2 TEMP_NATIVE, H-3 TEMP_NATIVE, H-4 TEMP_NATIVE, H-5 TEMP_NATIVE, H-6 TEMP_NATIVE |
| B2 | 9 | 0.06 | 0.00 | 0.08 | non | G-arrêt PHYS, G-2a <0,5 PHYS, G-2b <0,5 PHYS, G-3 <0,5 PHYS, G-4 <0,5 PHYS, G-5 <0,5 PHYS, G-7 <0,5 PHYS, G-8 <0,5 PHYS, G-9 <0,5 PHYS, G-arrêt TEMP_NATIVE, G-2a <0,5 TEMP_NATIVE, G-2b <0,5 TEMP_NATIVE, G-3 <0,5 TEMP_NATIVE, G-4 <0,5 TEMP_NATIVE, G-5 <0,5 TEMP_NATIVE, G-7 <0,5 TEMP_NATIVE, G-8 <0,5 TEMP_NATIVE, G-9 <0,5 TEMP_NATIVE, H-1 PHYS, H-2 PHYS, H-3 PHYS, H-4 PHYS, H-5 PHYS, H-6 PHYS, H-1 TEMP_NATIVE, H-2 TEMP_NATIVE, H-3 TEMP_NATIVE, H-4 TEMP_NATIVE, H-5 TEMP_NATIVE, H-6 TEMP_NATIVE |
| B2 | 10 | 0.06 | 0.00 | 0.08 | non | G-arrêt PHYS, G-2a <0,5 PHYS, G-2b <0,5 PHYS, G-3 <0,5 PHYS, G-4 <0,5 PHYS, G-5 <0,5 PHYS, G-7 <0,5 PHYS, G-8 <0,5 PHYS, G-9 <0,5 PHYS, G-arrêt TEMP_NATIVE, G-2a <0,5 TEMP_NATIVE, G-2b <0,5 TEMP_NATIVE, G-3 <0,5 TEMP_NATIVE, G-4 <0,5 TEMP_NATIVE, G-5 <0,5 TEMP_NATIVE, G-7 <0,5 TEMP_NATIVE, G-8 <0,5 TEMP_NATIVE, G-9 <0,5 TEMP_NATIVE, H-1 PHYS, H-2 PHYS, H-3 PHYS, H-4 PHYS, H-5 PHYS, H-6 PHYS, H-1 TEMP_NATIVE, H-2 TEMP_NATIVE, H-3 TEMP_NATIVE, H-4 TEMP_NATIVE, H-5 TEMP_NATIVE, H-6 TEMP_NATIVE |
| C | 1 | 0.98 | 1.00 | 0.95 | non | NO_COMPUTE.free, H-3 PHYS |
| C | 2 | 0.98 | 1.00 | 0.97 | non | NO_COMPUTE.free |
| C | 3 | 0.98 | 1.00 | 0.97 | oui | — |
| C | 4 | 1.00 | 1.00 | 1.00 | oui | — |
| C | 5 | 0.98 | 1.00 | 0.98 | non | NO_COMPUTE.free |
| C | 6 | 1.00 | 1.00 | 1.00 | non | PHYS_IID.free, NO_COMPUTE.free |
| C | 7 | 0.75 | 0.98 | 0.92 | non | G-1 e2e PHYS, NO_COMPUTE.free, H-4 PHYS |
| C | 8 | 1.00 | 1.00 | 0.99 | non | NO_COMPUTE.free |
| C | 9 | 0.33 | 0.99 | 0.96 | non | G-1 e2e PHYS, G-1 e2e TEMP_NATIVE |
| C | 10 | 1.00 | 1.00 | 1.00 | oui | — |
| D | 1 | 1.00 | 1.00 | 1.00 | oui | — |
| D | 2 | 1.00 | 1.00 | 0.99 | oui | — |
| D | 3 | 0.99 | 1.00 | 0.99 | oui | — |
| D | 4 | 1.00 | 1.00 | 1.00 | oui | — |
| D | 5 | 0.98 | 1.00 | 0.98 | non | NO_COMPUTE.free |
| D | 6 | 1.00 | 1.00 | 1.00 | non | NO_COMPUTE.free |
| D | 7 | 1.00 | 1.00 | 1.00 | oui | — |
| D | 8 | 0.99 | 1.00 | 0.99 | oui | — |
| D | 9 | 1.00 | 1.00 | 1.00 | oui | — |
| D | 10 | 1.00 | 1.00 | 1.00 | oui | — |
| E | 1 | 0.98 | 1.00 | 0.98 | oui | — |
| E | 2 | 1.00 | 1.00 | 0.99 | non | NO_COMPUTE.free |
| E | 3 | 0.99 | 1.00 | 0.99 | oui | — |
| E | 4 | 1.00 | 1.00 | 1.00 | oui | — |
| E | 5 | 0.99 | 1.00 | 0.99 | non | NO_COMPUTE.free |
| E | 6 | 1.00 | 1.00 | 1.00 | non | NO_COMPUTE.free |
| E | 7 | 0.99 | 1.00 | 0.99 | non | NO_COMPUTE.free |
| E | 8 | 0.98 | 1.00 | 0.98 | oui | — |
| E | 9 | 0.99 | 1.00 | 0.99 | non | NO_COMPUTE.free |
| E | 10 | 1.00 | 1.00 | 1.00 | oui | — |
| Cp | 1 | 0.97 | 0.99 | 0.96 | oui | — |
| Cp | 2 | 0.98 | 1.00 | 0.97 | oui | — |
| Cp | 3 | 0.98 | 1.00 | 0.98 | oui | — |
| Cp | 4 | 0.98 | 1.00 | 0.98 | oui | — |
| Cp | 5 | 0.98 | 1.00 | 0.89 | non | H-3 PHYS, H-6 PHYS |
| Cp | 6 | 1.00 | 1.00 | 1.00 | oui | — |
| Cp | 7 | 0.99 | 1.00 | 1.00 | oui | — |
| Cp | 8 | 0.79 | 0.71 | 0.42 | non | G-arrêt PHYS, G-5 <0,5 PHYS, G-8 <0,5 PHYS, G-arrêt TEMP_NATIVE, G-5 <0,5 TEMP_NATIVE, G-8 <0,5 TEMP_NATIVE, H-1 PHYS, H-2 PHYS, H-3 PHYS, H-4 PHYS, H-5 PHYS, H-6 PHYS, H-1 TEMP_NATIVE, H-2 TEMP_NATIVE, H-3 TEMP_NATIVE, H-4 TEMP_NATIVE, H-5 TEMP_NATIVE |
| Cp | 9 | 1.00 | 1.00 | 1.00 | oui | — |
| Cp | 10 | 1.00 | 1.00 | 1.00 | oui | — |
| B3 | 1 | 0.11 | 0.06 | 0.08 | non | G-arrêt PHYS, G-2a <0,5 PHYS, G-2b <0,5 PHYS, G-3 <0,5 PHYS, G-4 <0,5 PHYS, G-5 <0,5 PHYS, G-7 <0,5 PHYS, G-8 <0,5 PHYS, G-9 <0,5 PHYS, G-arrêt TEMP_NATIVE, G-2b <0,5 TEMP_NATIVE, G-3 <0,5 TEMP_NATIVE, G-4 <0,5 TEMP_NATIVE, G-5 <0,5 TEMP_NATIVE, G-7 <0,5 TEMP_NATIVE, G-8 <0,5 TEMP_NATIVE, G-9 <0,5 TEMP_NATIVE, H-1 PHYS, H-2 PHYS, H-3 PHYS, H-4 PHYS, H-5 PHYS, H-6 PHYS, H-1 TEMP_NATIVE, H-2 TEMP_NATIVE, H-3 TEMP_NATIVE, H-4 TEMP_NATIVE, H-5 TEMP_NATIVE, H-6 TEMP_NATIVE |
| B3 | 2 | 0.18 | 0.09 | 0.12 | non | G-arrêt PHYS, G-2a <0,5 PHYS, G-2b <0,5 PHYS, G-3 <0,5 PHYS, G-4 <0,5 PHYS, G-5 <0,5 PHYS, G-7 <0,5 PHYS, G-8 <0,5 PHYS, G-9 <0,5 PHYS, G-arrêt TEMP_NATIVE, G-2a <0,5 TEMP_NATIVE, G-2b <0,5 TEMP_NATIVE, G-3 <0,5 TEMP_NATIVE, G-4 <0,5 TEMP_NATIVE, G-5 <0,5 TEMP_NATIVE, G-7 <0,5 TEMP_NATIVE, G-8 <0,5 TEMP_NATIVE, G-9 <0,5 TEMP_NATIVE, H-1 PHYS, H-2 PHYS, H-3 PHYS, H-4 PHYS, H-5 PHYS, H-6 PHYS, H-1 TEMP_NATIVE, H-2 TEMP_NATIVE, H-3 TEMP_NATIVE, H-4 TEMP_NATIVE, H-5 TEMP_NATIVE, H-6 TEMP_NATIVE |
| B3 | 3 | 0.06 | 0.00 | 0.08 | non | G-arrêt PHYS, G-2a <0,5 PHYS, G-2b <0,5 PHYS, G-3 <0,5 PHYS, G-4 <0,5 PHYS, G-5 <0,5 PHYS, G-7 <0,5 PHYS, G-8 <0,5 PHYS, G-9 <0,5 PHYS, G-arrêt TEMP_NATIVE, G-2a <0,5 TEMP_NATIVE, G-2b <0,5 TEMP_NATIVE, G-3 <0,5 TEMP_NATIVE, G-4 <0,5 TEMP_NATIVE, G-5 <0,5 TEMP_NATIVE, G-7 <0,5 TEMP_NATIVE, G-8 <0,5 TEMP_NATIVE, G-9 <0,5 TEMP_NATIVE, H-1 PHYS, H-2 PHYS, H-3 PHYS, H-4 PHYS, H-5 PHYS, H-6 PHYS, H-1 TEMP_NATIVE, H-2 TEMP_NATIVE, H-3 TEMP_NATIVE, H-4 TEMP_NATIVE, H-5 TEMP_NATIVE, H-6 TEMP_NATIVE |
| B3 | 4 | 0.01 | 0.00 | 0.07 | non | G-arrêt PHYS, G-2a <0,5 PHYS, G-2b <0,5 PHYS, G-3 <0,5 PHYS, G-4 <0,5 PHYS, G-5 <0,5 PHYS, G-7 <0,5 PHYS, G-8 <0,5 PHYS, G-9 <0,5 PHYS, G-1 e2e PHYS, G-arrêt TEMP_NATIVE, G-2a <0,5 TEMP_NATIVE, G-2b <0,5 TEMP_NATIVE, G-3 <0,5 TEMP_NATIVE, G-4 <0,5 TEMP_NATIVE, G-5 <0,5 TEMP_NATIVE, G-7 <0,5 TEMP_NATIVE, G-8 <0,5 TEMP_NATIVE, G-9 <0,5 TEMP_NATIVE, G-1 e2e TEMP_NATIVE, H-1 PHYS, H-2 PHYS, H-3 PHYS, H-4 PHYS, H-5 PHYS, H-6 PHYS, H-1 TEMP_NATIVE, H-2 TEMP_NATIVE, H-3 TEMP_NATIVE, H-4 TEMP_NATIVE, H-5 TEMP_NATIVE, H-6 TEMP_NATIVE |
| B3 | 5 | 0.06 | 0.00 | 0.08 | non | G-arrêt PHYS, G-2a <0,5 PHYS, G-2b <0,5 PHYS, G-3 <0,5 PHYS, G-4 <0,5 PHYS, G-5 <0,5 PHYS, G-7 <0,5 PHYS, G-8 <0,5 PHYS, G-9 <0,5 PHYS, G-arrêt TEMP_NATIVE, G-2a <0,5 TEMP_NATIVE, G-2b <0,5 TEMP_NATIVE, G-3 <0,5 TEMP_NATIVE, G-4 <0,5 TEMP_NATIVE, G-5 <0,5 TEMP_NATIVE, G-7 <0,5 TEMP_NATIVE, G-8 <0,5 TEMP_NATIVE, G-9 <0,5 TEMP_NATIVE, NO_COMPUTE.free, H-1 PHYS, H-2 PHYS, H-3 PHYS, H-4 PHYS, H-5 PHYS, H-6 PHYS, H-1 TEMP_NATIVE, H-2 TEMP_NATIVE, H-3 TEMP_NATIVE, H-4 TEMP_NATIVE, H-5 TEMP_NATIVE, H-6 TEMP_NATIVE |
| B3 | 6 | 0.06 | 0.00 | 0.08 | non | G-arrêt PHYS, G-2a <0,5 PHYS, G-2b <0,5 PHYS, G-3 <0,5 PHYS, G-4 <0,5 PHYS, G-5 <0,5 PHYS, G-7 <0,5 PHYS, G-8 <0,5 PHYS, G-9 <0,5 PHYS, G-arrêt TEMP_NATIVE, G-2a <0,5 TEMP_NATIVE, G-2b <0,5 TEMP_NATIVE, G-3 <0,5 TEMP_NATIVE, G-4 <0,5 TEMP_NATIVE, G-5 <0,5 TEMP_NATIVE, G-7 <0,5 TEMP_NATIVE, G-8 <0,5 TEMP_NATIVE, G-9 <0,5 TEMP_NATIVE, H-1 PHYS, H-2 PHYS, H-3 PHYS, H-4 PHYS, H-5 PHYS, H-6 PHYS, H-1 TEMP_NATIVE, H-2 TEMP_NATIVE, H-3 TEMP_NATIVE, H-4 TEMP_NATIVE, H-5 TEMP_NATIVE, H-6 TEMP_NATIVE |
| B3 | 7 | 0.03 | 0.00 | 0.07 | non | G-arrêt PHYS, G-2a <0,5 PHYS, G-2b <0,5 PHYS, G-3 <0,5 PHYS, G-4 <0,5 PHYS, G-5 <0,5 PHYS, G-7 <0,5 PHYS, G-8 <0,5 PHYS, G-9 <0,5 PHYS, G-1 e2e PHYS, G-arrêt TEMP_NATIVE, G-2a <0,5 TEMP_NATIVE, G-2b <0,5 TEMP_NATIVE, G-3 <0,5 TEMP_NATIVE, G-4 <0,5 TEMP_NATIVE, G-5 <0,5 TEMP_NATIVE, G-7 <0,5 TEMP_NATIVE, G-8 <0,5 TEMP_NATIVE, G-9 <0,5 TEMP_NATIVE, G-1 e2e TEMP_NATIVE, H-1 PHYS, H-2 PHYS, H-3 PHYS, H-4 PHYS, H-5 PHYS, H-6 PHYS, H-1 TEMP_NATIVE, H-2 TEMP_NATIVE, H-3 TEMP_NATIVE, H-4 TEMP_NATIVE, H-5 TEMP_NATIVE, H-6 TEMP_NATIVE |
| B3 | 8 | 0.09 | 0.03 | 0.08 | non | G-arrêt PHYS, G-2a <0,5 PHYS, G-2b <0,5 PHYS, G-3 <0,5 PHYS, G-4 <0,5 PHYS, G-5 <0,5 PHYS, G-7 <0,5 PHYS, G-8 <0,5 PHYS, G-9 <0,5 PHYS, G-arrêt TEMP_NATIVE, G-2a <0,5 TEMP_NATIVE, G-2b <0,5 TEMP_NATIVE, G-3 <0,5 TEMP_NATIVE, G-4 <0,5 TEMP_NATIVE, G-5 <0,5 TEMP_NATIVE, G-7 <0,5 TEMP_NATIVE, G-8 <0,5 TEMP_NATIVE, G-9 <0,5 TEMP_NATIVE, H-1 PHYS, H-2 PHYS, H-3 PHYS, H-4 PHYS, H-5 PHYS, H-6 PHYS, H-1 TEMP_NATIVE, H-2 TEMP_NATIVE, H-3 TEMP_NATIVE, H-4 TEMP_NATIVE, H-5 TEMP_NATIVE, H-6 TEMP_NATIVE |
| B3 | 9 | 0.06 | 0.00 | 0.08 | non | G-arrêt PHYS, G-2a <0,5 PHYS, G-2b <0,5 PHYS, G-3 <0,5 PHYS, G-4 <0,5 PHYS, G-5 <0,5 PHYS, G-7 <0,5 PHYS, G-8 <0,5 PHYS, G-9 <0,5 PHYS, G-arrêt TEMP_NATIVE, G-2a <0,5 TEMP_NATIVE, G-2b <0,5 TEMP_NATIVE, G-3 <0,5 TEMP_NATIVE, G-4 <0,5 TEMP_NATIVE, G-5 <0,5 TEMP_NATIVE, G-7 <0,5 TEMP_NATIVE, G-8 <0,5 TEMP_NATIVE, G-9 <0,5 TEMP_NATIVE, H-1 PHYS, H-2 PHYS, H-3 PHYS, H-4 PHYS, H-5 PHYS, H-6 PHYS, H-1 TEMP_NATIVE, H-2 TEMP_NATIVE, H-3 TEMP_NATIVE, H-4 TEMP_NATIVE, H-5 TEMP_NATIVE, H-6 TEMP_NATIVE |
| B3 | 10 | 0.06 | 0.00 | 0.08 | non | G-arrêt PHYS, G-2a <0,5 PHYS, G-2b <0,5 PHYS, G-3 <0,5 PHYS, G-4 <0,5 PHYS, G-5 <0,5 PHYS, G-7 <0,5 PHYS, G-8 <0,5 PHYS, G-9 <0,5 PHYS, G-arrêt TEMP_NATIVE, G-2a <0,5 TEMP_NATIVE, G-2b <0,5 TEMP_NATIVE, G-3 <0,5 TEMP_NATIVE, G-4 <0,5 TEMP_NATIVE, G-5 <0,5 TEMP_NATIVE, G-7 <0,5 TEMP_NATIVE, G-8 <0,5 TEMP_NATIVE, G-9 <0,5 TEMP_NATIVE, H-1 PHYS, H-2 PHYS, H-3 PHYS, H-4 PHYS, H-5 PHYS, H-6 PHYS, H-1 TEMP_NATIVE, H-2 TEMP_NATIVE, H-3 TEMP_NATIVE, H-4 TEMP_NATIVE, H-5 TEMP_NATIVE, H-6 TEMP_NATIVE |
| F1 | 1 | 0.99 | 1.00 | 0.99 | oui | — |
| F1 | 2 | 1.00 | 1.00 | 0.99 | oui | — |
| F1 | 3 | 0.99 | 1.00 | 0.99 | oui | — |
| F1 | 4 | 0.49 | 0.50 | 0.49 | non | G-arrêt TEMP_NATIVE, G-2a <0,5 TEMP_NATIVE, G-2b <0,5 TEMP_NATIVE, G-3 <0,5 TEMP_NATIVE, G-4 <0,5 TEMP_NATIVE, G-5 <0,5 TEMP_NATIVE, G-7 <0,5 TEMP_NATIVE, G-8 <0,5 TEMP_NATIVE, G-9 <0,5 TEMP_NATIVE, G-1 e2e TEMP_NATIVE, S1.free, H-1 TEMP_NATIVE, H-2 TEMP_NATIVE, H-3 TEMP_NATIVE, H-4 TEMP_NATIVE, H-5 TEMP_NATIVE, H-6 TEMP_NATIVE |
| F1 | 5 | 1.00 | 1.00 | 0.99 | non | NO_COMPUTE.free |
| F1 | 6 | 0.99 | 1.00 | 1.00 | oui | — |
| F1 | 7 | 1.00 | 1.00 | 1.00 | non | NO_COMPUTE.free |
| F1 | 8 | 1.00 | 1.00 | 1.00 | oui | — |
| F1 | 9 | 1.00 | 1.00 | 1.00 | oui | — |
| F1 | 10 | 0.98 | 1.00 | 0.98 | oui | — |
| DX | 1 | 1.00 | 1.00 | 0.99 | oui | — |
| DX | 2 | 1.00 | 1.00 | 0.99 | oui | — |
| DX | 3 | 0.99 | 1.00 | 0.99 | oui | — |
| DX | 4 | 1.00 | 1.00 | 1.00 | oui | — |
| DX | 5 | 0.52 | 0.50 | 0.50 | non | G-arrêt TEMP_NATIVE, G-2a <0,5 TEMP_NATIVE, G-2b <0,5 TEMP_NATIVE, G-3 <0,5 TEMP_NATIVE, G-4 <0,5 TEMP_NATIVE, G-5 <0,5 TEMP_NATIVE, G-7 <0,5 TEMP_NATIVE, G-8 <0,5 TEMP_NATIVE, G-9 <0,5 TEMP_NATIVE, G-1 e2e TEMP_NATIVE, S1.free, H-1 TEMP_NATIVE, H-2 TEMP_NATIVE, H-3 TEMP_NATIVE, H-4 TEMP_NATIVE, H-5 TEMP_NATIVE, H-6 TEMP_NATIVE |
| DX | 6 | 1.00 | 1.00 | 1.00 | oui | — |
| DX | 7 | 0.99 | 1.00 | 0.99 | oui | — |
| DX | 8 | 1.00 | 0.99 | 0.94 | non | H-4 TEMP_NATIVE |
| DX | 9 | 1.00 | 1.00 | 1.00 | oui | — |
| DX | 10 | 1.00 | 1.00 | 0.99 | oui | — |
| DXT | 1 | 0.99 | 1.00 | 0.99 | oui | — |
| DXT | 2 | 1.00 | 1.00 | 0.99 | oui | — |
| DXT | 3 | 0.99 | 1.00 | 0.99 | oui | — |
| DXT | 4 | 1.00 | 1.00 | 1.00 | oui | — |
| DXT | 5 | 1.00 | 1.00 | 0.99 | oui | — |
| DXT | 6 | 1.00 | 1.00 | 1.00 | oui | — |
| DXT | 7 | 0.99 | 1.00 | 0.99 | oui | — |
| DXT | 8 | 1.00 | 1.00 | 0.99 | oui | — |
| DXT | 9 | 0.99 | 0.98 | 0.91 | non | H-4 TEMP_NATIVE |
| DXT | 10 | 0.99 | 1.00 | 0.99 | oui | — |
| F2 | 1 | 1.00 | 1.00 | 0.99 | oui | — |
| F2 | 2 | 1.00 | 1.00 | 1.00 | oui | — |
| F2 | 3 | 0.85 | 0.89 | 0.96 | non | G-arrêt TEMP_NATIVE, G-2a <0,5 TEMP_NATIVE, G-2b <0,5 TEMP_NATIVE, G-1 e2e TEMP_NATIVE |
| F2 | 4 | 0.99 | 1.00 | 0.99 | oui | — |
| F2 | 5 | 1.00 | 1.00 | 1.00 | oui | — |
| F2 | 6 | 0.96 | 1.00 | 0.94 | non | H-3 PHYS |
| F2 | 7 | 1.00 | 1.00 | 1.00 | oui | — |
| F2 | 8 | 1.00 | 1.00 | 1.00 | oui | — |
| F2 | 9 | 0.99 | 1.00 | 0.99 | oui | — |
| F2 | 10 | 0.99 | 1.00 | 0.98 | oui | — |

## Mesures séparées (moyennes sur toutes les graines du bras, STD ; PHYS / TEMP_NATIVE)

| bras | arrêt prématuré G-2..G-9 | continuation inutile G-2..G-9 | sélection de branche (G-2..G-8) | e2e G-1 L1–L5 | e2e H-5 (L6–7) | arrêt exact H-4 (densité) | arrêt exact G-2b (distracteurs) |
|---|---|---|---|---|---|---|---|
| A2 | 0.00 / 0.00 | 0.65 / 0.99 | 1.00 / 1.00 | 0.91 / 0.88 | 0.41 / 0.38 | 0.00 / 0.00 | 0.00 / 0.00 |
| B2 | 0.00 / 0.00 | 0.62 / 0.99 | 1.00 / 1.00 | 0.97 / 0.95 | 0.51 / 0.46 | 0.10 / 0.00 | 0.06 / 0.00 |
| C | 0.00 / 0.00 | 0.00 / 0.00 | 1.00 / 1.00 | 0.93 / 0.96 | 0.83 / 0.91 | 0.95 / 1.00 | 1.00 / 1.00 |
| D | 0.00 / 0.00 | 0.00 / 0.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| E | 0.00 / 0.00 | 0.00 / 0.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| Cp | 0.00 / 0.00 | 0.01 / 0.03 | 1.00 / 1.00 | 1.00 / 1.00 | 0.95 / 0.95 | 0.90 / 0.90 | 1.00 / 1.00 |
| B3 | 0.00 / 0.00 | 0.65 / 0.96 | 0.99 / 1.00 | 0.89 / 0.91 | 0.41 / 0.41 | 0.00 / 0.00 | 0.00 / 0.01 |
| F1 | 0.00 / 0.00 | 0.00 / 0.03 | 1.00 / 1.00 | 1.00 / 0.90 | 1.00 / 0.90 | 1.00 / 0.90 | 1.00 / 0.90 |
| DX | 0.00 / 0.00 | 0.00 / 0.00 | 1.00 / 1.00 | 1.00 / 0.90 | 1.00 / 0.90 | 1.00 / 0.85 | 1.00 / 0.90 |
| DXT | 0.00 / 0.00 | 0.00 / 0.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 0.91 | 1.00 / 1.00 |
| F2 | 0.00 / 0.00 | 0.00 / 0.00 | 1.00 / 1.00 | 1.00 / 0.95 | 1.00 / 0.98 | 1.00 / 1.00 | 1.00 / 0.94 |

## Généralisation récursive : e2e de G-1 par longueur (PHYS / TEMP_NATIVE, moyenne des graines)

| bras | L1 | L2 | L3 | L4 | L5 |
|---|---|---|---|---|---|
| A2 | 1.00 / 1.00 | 0.95 / 0.93 | 0.89 / 0.87 | 0.88 / 0.80 | 0.83 / 0.80 |
| B2 | 1.00 / 1.00 | 0.99 / 0.97 | 0.97 / 0.94 | 0.96 / 0.93 | 0.95 / 0.92 |
| C | 1.00 / 1.00 | 0.98 / 0.98 | 0.90 / 0.96 | 0.90 / 0.92 | 0.86 / 0.93 |
| D | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| E | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| Cp | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| B3 | 1.00 / 1.00 | 0.91 / 0.93 | 0.86 / 0.88 | 0.86 / 0.87 | 0.83 / 0.85 |
| F1 | 1.00 / 0.90 | 1.00 / 0.90 | 1.00 / 0.90 | 1.00 / 0.90 | 1.00 / 0.90 |
| DX | 1.00 / 0.90 | 1.00 / 0.91 | 1.00 / 0.90 | 1.00 / 0.90 | 1.00 / 0.90 |
| DXT | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| F2 | 1.00 / 0.94 | 1.00 / 0.96 | 1.00 / 0.96 | 1.00 / 0.95 | 1.00 / 0.95 |

## Comparaisons entre bras (test exact de Fisher bilatéral sur les graines SS2)

| comparaison | taux 1 | taux 2 | p |
|---|---|---|---|
| C contre B2 | 3/10 | 0/10 | 0.211 |
| D contre B2 | 8/10 | 0/10 | 0.001 |
| E contre B2 | 5/10 | 0/10 | 0.033 |
| E contre C | 5/10 | 3/10 | 0.650 |
| E contre D | 5/10 | 8/10 | 0.350 |
| C contre B3 | 3/10 | 0/10 | 0.211 |
| C contre Cp | 3/10 | 8/10 | 0.070 |
| B2 contre A2 | 0/10 | 0/10 | 1.000 |

## Verdict des hypothèses pré-enregistrées

- **H-R1** (C ≥ B2 + 0,3 et p < 0,05) : **NON SOUTENUE** [C 0.30, B2 0.00, p=0.211]
- **H-R2** (D ≥ B2 + 0,3 et p < 0,05) : **SOUTENUE** [D 0.80, B2 0.00, p=0.001]
- **H-R3** (E ≥ max(C, D), E ≥ 0,8, écart-type du score G ≤ 0,15) : **NON SOUTENUE** [E 0.50, C 0.30, D 0.80, écart-type 0.00]
- **H-R4** (taux SS2 cohérent avec G seul, écart ≤ 0,2 pour C, D, E) : **SOUTENUE** [ C : G seul 0.30 / SS2 0.30 ; D : G seul 0.80 / SS2 0.80 ; E : G seul 0.50 / SS2 0.50 ; ]
- **H-R5** (attribution : C meilleur que B2×3 et C′ avec p < 0,05) : **NON SOUTENUE** [C 0.30, B2×3 0.00 (p=0.211), C′ 0.80 (p=0.070)]
- **H-R6** (Spearman validation structurelle ↔ score H ≥ 0,7, toutes graines de tous les bras) : **SOUTENUE** [rho = 0.97, n = 110]
- **H-F1** (taux SS2 ≥ 0,9) : **NON SOUTENUE** [F1 7/10]
- **H-F2** (taux SS2 ≥ 0,9) : **NON SOUTENUE** [F2 8/10]
- **H-F3** (recette recommandée = taux SS2 le plus élevé, à égalité le moins coûteux ; ordre de coût D < F2 < Cp < F1) : **D** [taux 0.80] ; aucun bras n'atteint 0,9 : la recommandation reste D (0,80) avec la défaillance NO_COMPUTE connue

## Coût d'entraînement

| bras | sessions | époques | secondes moyennes (fils parallèles, horloge murale) |
|---|---|---|---|
| A2 | 1500 | 24 | 288 |
| B2 | 1500 | 24 | 273 |
| C | 1500 | 24 | 1260 |
| D | 1500 | 24 | 518 |
| E | 1500 | 24 | 1767 |
| Cp | 1500 | 24 | 1269 |
| B3 | 1500 | 72 | 820 |
| F1 | 1500 | 24 | 1588 |
| DX | 1500 | 24 | 418 |
| DXT | 1500 | 24 | 421 |
| F2 | 1500 | 24 | 418 |

## Graines SS2 : robustesse (identifiants inédits, topologies inédites, contrefactuels)

| bras | graine | arrêt exact G-2..G-9 NEWID | TOPO | NEWID_TOPO | permutation des relations : suit la nouvelle structure | rename : même décision | ajout de concepts sans relation : même décision | relation supprimée : arrêt |
|---|---|---|---|---|---|---|---|---|
| C | 3 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| C | 4 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| C | 10 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| D | 1 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| D | 2 | 1.00 / 0.90 | 1.00 / 1.00 | 1.00 / 0.92 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| D | 3 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| D | 4 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| D | 7 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| D | 8 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| D | 9 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| D | 10 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| E | 1 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| E | 3 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| E | 4 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| E | 8 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| E | 10 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| Cp | 1 | (non évalué) |||||||
| Cp | 2 | (non évalué) |||||||
| Cp | 3 | (non évalué) |||||||
| Cp | 4 | (non évalué) |||||||
| Cp | 6 | (non évalué) |||||||
| Cp | 7 | (non évalué) |||||||
| Cp | 9 | (non évalué) |||||||
| Cp | 10 | (non évalué) |||||||
| F1 | 1 | (non évalué) |||||||
| F1 | 2 | (non évalué) |||||||
| F1 | 3 | (non évalué) |||||||
| F1 | 6 | (non évalué) |||||||
| F1 | 8 | (non évalué) |||||||
| F1 | 9 | (non évalué) |||||||
| F1 | 10 | (non évalué) |||||||
| DX | 1 | (non évalué) |||||||
| DX | 2 | (non évalué) |||||||
| DX | 3 | (non évalué) |||||||
| DX | 4 | (non évalué) |||||||
| DX | 6 | (non évalué) |||||||
| DX | 7 | (non évalué) |||||||
| DX | 9 | (non évalué) |||||||
| DX | 10 | (non évalué) |||||||
| DXT | 1 | (non évalué) |||||||
| DXT | 2 | (non évalué) |||||||
| DXT | 3 | (non évalué) |||||||
| DXT | 4 | (non évalué) |||||||
| DXT | 5 | (non évalué) |||||||
| DXT | 6 | (non évalué) |||||||
| DXT | 7 | (non évalué) |||||||
| DXT | 8 | (non évalué) |||||||
| DXT | 10 | (non évalué) |||||||
| F2 | 1 | (non évalué) |||||||
| F2 | 2 | (non évalué) |||||||
| F2 | 4 | (non évalué) |||||||
| F2 | 5 | (non évalué) |||||||
| F2 | 7 | (non évalué) |||||||
| F2 | 8 | (non évalué) |||||||
| F2 | 9 | (non évalué) |||||||
| F2 | 10 | (non évalué) |||||||
