# REPORT V21 — SEG-05 phase 1 : sélection unique, sélection itérée, réorganisation des unités — 2026-12-06
Protocole figé : `PREREGISTRATION_V21_SEG05.md` (`freeze-seg05-devseg.txt`).
- 18 exécutions, journaux `seg05/P1/`, analyse `seg05/analyze.py seg05`, synthèse `seg05/P1/summary.txt`.
- Contrôles 12/12. Diagnostic préalable : `REPORT_V21_SEG05_PHASE0.md`. Pilote exploratoire, borné.

## Résultats
| cond_unité | vrais | cand | F1 | um | T3b | K14 | subS | nr | p4 | p56 | p7 | expq | dropValid | secs | K8 a/g | changement monde (K3 av→ap ; non touchées conservées/n, correctes ; touchées conservées/n, correctes) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| STAT_single_i1_w17 | 15 | 30 | 0.925 | 0.907 | 0.86 | 0.996 | 1.0 | 0.71 | 0.974 | 0.822 | 0.842 | 0 | 14 | 107 | 0.91/0.98 | 0.455→0.995 ; 15/17, 15 ; 8/15, 8 |
| STAT_single_i2_w3 | 15 | 35 | 0.954 | 0.942 | 0.855 | 0.996 | 0.995 | 0.92 | 0.94 | 0.785 | 0.632 | 0 | 7 | 107 | 0.81/0.97 | 0.400→1.000 ; 19/22, 19 ; 10/16, 10 |
| STAT_single_i3_w5 | 15 | 38 | 0.9 | 0.878 | 0.865 | 0.998 | 1.0 | 0.995 | 0.947 | 0.811 | 0.692 | 0 | 12 | 100 | 0.86/0.99 | 0.450→1.000 ; 20/27, 20 ; 9/14, 9 |
| STAT_iter_i1_w17 | 15 | 16 | 0.995 | 0.993 | 0.97 | 1.0 | 1.0 | 0.665 | 0.971 | 0.853 | 0.84 | 0 | 14 | 104 | 0.91/1.00 | 0.455→1.000 ; 12/13, 12 ; 4/5, 4 |
| STAT_iter_i2_w3 | 15 | 15 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.925 | 0.963 | 0.798 | 0.708 | 0 | 17 | 109 | 0.81/0.99 | 0.400→0.995 ; 11/13, 11 ; 4/5, 4 |
| STAT_iter_i3_w5 | 14 | 15 | 0.959 | 1.04 | 0.985 | 0.999 | 0.99 | 0.975 | 0.975 | 0.883 | 0.771 | 0 | 19 | 117 | 0.88/0.97 | 0.450→1.000 ; 10/12, 10 ; 5/6, 5 |
| STAT_reorg_i1_w17 | 15 | 19 | 0.978 | 0.972 | 0.965 | 1.0 | 1.0 | 0.765 | 0.971 | 0.91 | 0.75 | 5522 | 13 | 110 | 0.90/0.99 | 0.455→0.995 ; 12/16, 12 ; 5/6, 5 |
| STAT_reorg_i2_w3 | 15 | 17 | 0.99 | 0.987 | 0.98 | 0.999 | 1.0 | 0.95 | 0.968 | 0.791 | 0.75 | 5622 | 18 | 108 | 0.82/1.00 | 0.400→1.000 ; 11/14, 11 ; 4/6, 4 |
| STAT_reorg_i3_w5 | 14 | 30 | 0.89 | 1.018 | 0.94 | 0.982 | 0.94 | 0.975 | 0.938 | 0.713 | 0.475 | 5266 | 25 | 109 | 0.77/0.88 | 0.450→0.940 ; 18/27, 13 ; 4/6, 4 |
| RAND_single_i1_w17 | 7 | 16 | 0.502 | 2.022 | 0.64 | 0.719 | 0.475 | 0.53 | 0.808 | 0.308 | 0.216 | 0 | 7 | 170 | 0.25/0.20 | 0.265→0.775 ; 14/17, 14 ; 3/4, 2 |
| RAND_single_i2_w3 | 6 | 22 | 0.518 | 1.932 | 0.675 | 0.791 | 0.535 | 0.88 | 0.83 | 0.366 | 0.298 | 0 | 3 | 183 | 0.35/0.32 | 0.305→0.815 ; 14/17, 14 ; 6/8, 5 |
| RAND_single_i3_w5 | 3 | 24 | 0.427 | 2.385 | 0.485 | 0.547 | 0.315 | 0.5 | 0.729 | 0.17 | 0.153 | 0 | 9 | 222 | 0.16/0.12 | 0.265→0.345 ; 20/24, 20 ; 4/5, 4 |
| RAND_iter_i1_w17 | 7 | 11 | 0.458 | 2.357 | 0.59 | 0.731 | 0.49 | 0.62 | 0.848 | 0.36 | 0.195 | 0 | 9 | 203 | 0.22/0.23 | 0.340→0.710 ; 8/10, 8 ; 2/3, 2 |
| RAND_iter_i2_w3 | 5 | 11 | 0.493 | 2.297 | 0.63 | 0.725 | 0.475 | 0.75 | 0.838 | 0.409 | 0.299 | 0 | 7 | 211 | 0.29/0.29 | 0.305→0.750 ; 9/11, 8 ; 2/2, 2 |
| RAND_iter_i3_w5 | 3 | 8 | 0.435 | 2.677 | 0.43 | 0.499 | 0.31 | 0.44 | 0.748 | 0.221 | 0.161 | 0 | 10 | 223 | 0.20/0.14 | 0.180→0.285 ; 6/11, 6 ; 1/2, 1 |
| RAND_reorg_i1_w17 | 14 | 25 | 0.915 | 0.967 | 0.885 | 0.999 | 1.0 | 0.76 | 0.984 | 0.869 | 0.889 | 5612 | 36 | 129 | 0.89/0.95 | 0.455→0.965 ; 12/18, 12 ; 5/10, 5 |
| RAND_reorg_i2_w3 | 14 | 24 | 0.927 | 1.033 | 0.93 | 0.99 | 0.985 | 0.965 | 0.95 | 0.703 | 0.588 | 5610 | 39 | 131 | 0.74/0.97 | 0.405→0.955 ; 12/17, 12 ; 4/10, 4 |
| RAND_reorg_i3_w5 | 12 | 37 | 0.673 | 1.365 | 0.875 | 0.762 | 0.6 | 0.815 | 0.635 | 0.269 | 0.2 | 5760 | 42 | 162 | 0.25/0.38 | 0.300→0.660 ; 14/35, 14 ; 4/5, 4 |

R1 RAND_reorg vs RAND_single : vrais mots [14, 14, 12] vs [7, 6, 3] ; T3b [0.885, 0.93, 0.875] vs [0.64, 0.675, 0.485] (Δ +0.297) → satisfait
R2 STAT_reorg vs STAT_single : T3b [0.965, 0.98, 0.94] vs [0.86, 0.855, 0.865] ; K1-4 [1.0, 0.999, 0.982] vs [0.996, 0.996, 0.998] → satisfait
R3 STAT_iter vs STAT_single : T3b [0.97, 1.0, 0.985] vs [0.86, 0.855, 0.865] Δ +0.125 sep True → satisfait
R3 RAND_iter vs RAND_single : T3b [0.59, 0.63, 0.43] vs [0.64, 0.675, 0.485] Δ -0.050 sep False → non satisfait
R4 (reorg) : non touchées correctes conservées / touchées conservées-correctes ou abandonnées — voir tableau (calcul ci-dessous)
  STAT_reorg_i1_w17: non touchées correctes et conservées 12/16 ; touchées : conservées 5/6 dont correctes 5, abandonnées 1 → (correctes+abandonnées)/n = 1.00
  STAT_reorg_i2_w3: non touchées correctes et conservées 11/14 ; touchées : conservées 4/6 dont correctes 4, abandonnées 2 → (correctes+abandonnées)/n = 1.00
  STAT_reorg_i3_w5: non touchées correctes et conservées 13/27 ; touchées : conservées 4/6 dont correctes 4, abandonnées 2 → (correctes+abandonnées)/n = 1.00
  RAND_reorg_i1_w17: non touchées correctes et conservées 12/18 ; touchées : conservées 5/10 dont correctes 5, abandonnées 5 → (correctes+abandonnées)/n = 1.00
  RAND_reorg_i2_w3: non touchées correctes et conservées 12/17 ; touchées : conservées 4/10 dont correctes 4, abandonnées 6 → (correctes+abandonnées)/n = 1.00
  RAND_reorg_i3_w5: non touchées correctes et conservées 14/35 ; touchées : conservées 4/5 dont correctes 4, abandonnées 1 → (correctes+abandonnées)/n = 1.00
  STAT_iter_i1_w17: non touchées correctes et conservées 12/13 ; touchées : conservées 4/5 dont correctes 4, abandonnées 1 → (correctes+abandonnées)/n = 1.00
  STAT_iter_i2_w3: non touchées correctes et conservées 11/13 ; touchées : conservées 4/5 dont correctes 4, abandonnées 1 → (correctes+abandonnées)/n = 1.00
  STAT_iter_i3_w5: non touchées correctes et conservées 10/12 ; touchées : conservées 5/6 dont correctes 5, abandonnées 1 → (correctes+abandonnées)/n = 1.00
  STAT_single_i1_w17: non touchées correctes et conservées 15/17 ; touchées : conservées 8/15 dont correctes 8, abandonnées 7 → (correctes+abandonnées)/n = 1.00
  STAT_single_i2_w3: non touchées correctes et conservées 19/22 ; touchées : conservées 10/16 dont correctes 10, abandonnées 6 → (correctes+abandonnées)/n = 1.00
  STAT_single_i3_w5: non touchées correctes et conservées 20/27 ; touchées : conservées 9/14 dont correctes 9, abandonnées 5 → (correctes+abandonnées)/n = 1.00

Colonnes :
- vrais : vrais mots actifs (sur 15) ; cand : candidats actifs ; um : unités par mot.
- K14 : exactitude moyenne pour K = 1–4 (parenthésage aléatoire) ; nr : nouvelles réalisations K2 après expérience.
- p4/p56/p7 : exactitude selon la profondeur d'arbre (≤ 4, 5–6, ≥ 7) ; expq : requêtes des expériences de réorganisation.
- dropValid : unités déjà validées puis abandonnées (remise en question).

## Verdicts (critères figés)
- **R1, réorganisation sur proposition déficiente : satisfait.**
  - Vrais mots actifs : 14, 14 et 12 contre 7, 6 et 3 pour RAND_single, soit +7 à +9.
  - T3_BUDGET8 : 0,885, 0,93 et 0,875 contre 0,64, 0,675 et 0,485, soit Δ = +0,297, séparés.
  - À partir de fragments **aléatoires**, la réorganisation construit des unités de la taille du mot que la proposition ne contenait pas. Ses seules entrées sont des fusions de fragments adjacents fréquents, des subdivisions des unités incohérentes, l'utilité sur des expériences indépendantes et la cohérence d'exécution.
- **R2, non-régression sur la référence forte : satisfait.**
  - STAT_reorg T3b 0,965, 0,98 et 0,94 contre 0,86, 0,855 et 0,865.
  - K1–4 ≥ 0,98 dans les 3 unités.
- **R3, itération à budget de validation égal** :
  - STAT_iter contre STAT_single : +0,125, séparés. **Satisfait.**
  - RAND_iter contre RAND_single : −0,05. **Non satisfait** : sans opérations constructives, itérer l'abandon ne compense pas une mauvaise proposition.
- **R4, conservation et remise en question au changement du monde (reorg) : non satisfait.**
  - Les unités touchées sont toutes soit conservées et correctes, soit abandonnées (100 % dans 6/6).
  - La conservation des unités non touchées reste sous le seuil de 90 % : 75 %, 79 % et 48 % pour STAT_reorg ; 67 %, 71 % et 40 % pour RAND_reorg ; contre 74–88 % pour STAT_single.
  - **Réserve de mesure** : le dénominateur compte toutes les unités actives avant le changement, et pas seulement celles vérifiées correctes. Les regroupements abandonnés parce que devenus inutiles comptent comme pertes. Le critère est évalué tel qu'il est implémenté.

## Observations
1. **Le résultat C1 de SEG-04 change de signe avec l'itération.**
   - Une sélection unique n'apportait que +0,107 (SEG-04).
   - Cinq rondes à budget de validation égal donnent T3b 0,97–1,00, F1 0,96–1,00 et 15–16 candidats, presque exclusivement les vrais mots.
   - La remise en question est active : 14 à 19 unités déjà validées sont abandonnées plus tard.
2. **Les opérations constructives sont nécessaires quand la proposition est déficiente.**
   - Avec RAND, seul reorg dépasse la sélection : F1 0,67–0,93 contre 0,43–0,52 ; unités par mot 0,97–1,37 contre 1,9–2,7.
   - Coût : environ 5 600 requêtes d'expérience en plus, non appariées, et environ 25 % de temps en plus.
3. **Un cas d'échec partiel** (RAND_reorg (3, 5)) : 12 vrais mots, mais K1–4 0,76 et substitution 0,60. Des fragments résiduels gênent la composition.
4. La composition profonde (p7) suit la phase 0 : elle reste dépendante de l'opérateur et de la profondeur vue à l'entraînement.

## Limites
- La fusion et la subdivision sont des opérations **symboliques**. Les propositions de fusion se fondent sur des fréquences d'adjacence, celles de subdivision sur la cohérence d'exécution. **La décision** repose sur l'utilité mesurée par le réseau.
- Ce n'est pas une découverte entièrement neuronale.
- 3 unités, 1 lexique artificiel préfixe-libre.
