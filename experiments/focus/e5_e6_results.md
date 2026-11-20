# E5 — transfert physique → temporel avec le moteur de zoom (critères pré-enregistrés)

Régime physique seul, 3 graines, 24 epochs, n = 500. Cellule : % moyen (min–max). Ontologie de fond fournie à tous les épisodes des variantes Z ; les baselines A, C, A+FI n'utilisent pas d'ontologie.

## Étages sur S1 de TEMPORAL_RELWORDS (jeu d'origine ; critère principal)

| modèle | paramètres | argument A | argument B | structure | opération | calcul | bout-en-bout |
|---|---|---|---|---|---|---|---|
| A | 129785 | 85 (69–96) | 57 (50–63) | 50 (50–50) | 79 (63–91) | 100 (100–100) | 0 (0–0) |
| C | 152682 | 82 (76–90) | 79 (50–99) | 63 (51–81) | 77 (71–80) | 100 (100–100) | 14 (0–37) |
| A+FI | 130873 | 79 (54–94) | 88 (74–100) | 81 (50–100) | 95 (86–100) | 100 (100–100) | 25 (0–63) |
| Z0 | 143631 | 100 (100–100) | 100 (100–100) | 83 (50–100) | 85 (54–100) | 100 (100–100) | 67 (0–100) |
| Z0-p0 | 143631 | 100 (100–100) | 100 (100–100) | 59 (50–76) | 97 (91–100) | 100 (100–100) | 17 (0–51) |
| Z2 | 166528 | 100 (100–100) | 100 (100–100) | 83 (50–100) | 94 (83–100) | 100 (100–100) | 61 (0–100) |

## Bout-en-bout libre sur les autres sous-ensembles et le jeu complet

| modèle | S2 | S3 | S4 | TEMPORAL_RELWORDS complet |
|---|---|---|---|---|
| A | 0 (0–0) | 0 (0–0) | 0 (0–0) | 0 (0–0) |
| C | 18 (0–40) | 0 (0–0) | 0 (0–0) | 8 (2–19) |
| A+FI | 0 (0–0) | 0 (0–0) | 0 (0–0) | 9 (0–22) |
| Z0 | 58 (0–100) | 0 (0–0) | 0 (0–0) | 32 (0–50) |
| Z0-p0 | 13 (0–40) | 0 (0–0) | 0 (0–0) | 8 (0–24) |
| Z2 | 56 (0–100) | 0 (0–0) | 0 (0–0) | 30 (0–50) |

## P4 — la décision suit-elle le graphe ? TEMPORAL_NATIVE (mots BEFORE_BY / AFTER_BY ; jeu nouveau)

Précision de l'OPÉRATION (forçage) et bout-en-bout libre, selon l'ontologie fournie au moment du test. Les baselines n'utilisent pas l'ontologie : ces colonnes sont identiques pour elles.

| modèle | opération, ontologie correcte | opération, ontologie PERMUTÉE | opération, ontologie SUPPRIMÉE (jetons temporels) | libre, correcte | libre, permutée | libre, supprimée |
|---|---|---|---|---|---|---|
| A | 22 (3–35) | 22 (3–35) | 22 (3–35) | 0 (0–0) | 0 (0–0) | 0 (0–0) |
| C | 24 (1–60) | 24 (1–60) | 24 (1–60) | 2 (0–6) | 2 (0–6) | 2 (0–6) |
| A+FI | 28 (23–33) | 28 (23–33) | 28 (23–33) | 4 (0–12) | 4 (0–12) | 4 (0–12) |
| Z0 | 55 (23–81) | 5 (0–15) | 14 (0–23) | 32 (0–50) | 0 (0–0) | 3 (0–9) |
| Z0-p0 | 51 (43–67) | 20 (6–43) | 33 (12–43) | 5 (0–15) | 5 (0–15) | 5 (0–15) |
| Z2 | 58 (46–67) | 2 (0–5) | 20 (0–43) | 29 (0–50) | 1 (0–3) | 1 (0–3) |

## Contrôles (non-régression, anti-raccourci)

| modèle | physique IID | NO_COMPUTE | CONTROL_LOOKUP | physique AVEC jetons temporels |
|---|---|---|---|---|
| A | 100 (100–100) | 100 (99–100) | 83 (76–94) | 0 (0–0) |
| C | 100 (100–100) | 98 (96–100) | 87 (84–91) | 18 (0–33) |
| A+FI | 100 (100–100) | 100 (99–100) | 71 (59–85) | 23 (0–40) |
| Z0 | 100 (100–100) | 100 (100–100) | 100 (100–100) | 67 (0–100) |
| Z0-p0 | 100 (100–100) | 100 (100–100) | 100 (100–100) | 10 (0–30) |
| Z2 | 100 (100–100) | 100 (100–100) | 100 (100–100) | 67 (0–100) |

## Verdict des critères pré-enregistrés (E5)

- **Z0** : P1 (S1 ≥ 0,60 et ≥ meilleure baseline 0.25 + 0,40) SATISFAIT [S1 = 0.67] ; P2 (étages ≥ 0,90) NON SATISFAIT ; P3 (IID physique ≥ 0,97) SATISFAIT [1.00] ; P4 (opération NATIVE : correcte ≥ 0,90, permutée ≤ 0,30, écart ≥ 0,50) NON SATISFAIT [correcte 0.55, permutée 0.05, écart 0.50]
- **Z0-p0** : P1 (S1 ≥ 0,60 et ≥ meilleure baseline 0.25 + 0,40) NON SATISFAIT [S1 = 0.17] ; P2 (étages ≥ 0,90) NON SATISFAIT ; P3 (IID physique ≥ 0,97) SATISFAIT [1.00] ; P4 (opération NATIVE : correcte ≥ 0,90, permutée ≤ 0,30, écart ≥ 0,50) NON ÉVALUABLE (P1 non satisfait) [correcte 0.51, permutée 0.20, écart 0.31]
- **Z2** : P1 (S1 ≥ 0,60 et ≥ meilleure baseline 0.25 + 0,40) NON SATISFAIT [S1 = 0.61] ; P2 (étages ≥ 0,90) NON SATISFAIT ; P3 (IID physique ≥ 0,97) SATISFAIT [1.00] ; P4 (opération NATIVE : correcte ≥ 0,90, permutée ≤ 0,30, écart ≥ 0,50) NON ÉVALUABLE (P1 non satisfait) [correcte 0.58, permutée 0.02, écart 0.56]
- **P5 attribution** : anonymisation des feuilles S1(Z0) − S1(Z0-p0) = +0.50 (contribue, seuil 0,10)

# E6 / E3c / E4c — régime principal (non-régression, composition, focales)

| modèle | IID | NEW_SURFACE | COMPOSITIONAL (critère CEST-15 = 50) | CONTROL_LOOKUP | CONTROL_COMPUTE | nœuds contextuels / épisode IID |
|---|---|---|---|---|---|---|
| A | 100 (99–100) | 82 (77–88) | 40 (38–42) | 100 (100–100) | 100 (100–100) | 0.00 |
| C | 97 (90–100) | 77 (74–82) | 38 (38–38) | 100 (100–100) | 100 (100–100) | 1.87 |
| D | 100 (100–100) | 83 (79–86) | 28 (12–42) | 100 (100–100) | 100 (100–100) | 1.92 |
| Z0 | 93 (90–100) | 95 (92–100) | 30 (16–40) | 100 (100–100) | 100 (100–100) | 0.00 |
| Z0-p0 | 100 (100–100) | 99 (97–100) | 40 (38–41) | 100 (100–100) | 100 (100–100) | 0.00 |
| Z2 | 91 (90–92) | 91 (89–92) | 20 (14–26) | 100 (100–100) | 100 (100–100) | 2.28 |

## E4c — réutilisation d'un contexte en session de convention (poids figés ; D déjà mesuré : 94,3 % avec mémoire, 47,0 % sans)

| modèle | réutilisation AVEC mémoire | SANS mémoire (ablation) |
|---|---|---|
| Z2 | 90 (71–100) | 50 (49–51) |

Critère E4c : avec mémoire ≥ 0,90 → SATISFAIT [0.903] ; sans mémoire ≤ 0,60 → SATISFAIT [0.503]
