# V3 — raisonnement récursif et jetons non familiers (critères pré-enregistrés, amendement 3)

Physique seul, 3 graines, 24 epochs, n = 500. Cellule : % moyen (min–max).

## Longueur de chaîne et jeux complets (bout-en-bout libre)

| modèle | paramètres | S1 | S3 (chaîne 2) | S4 (chaîne 2 + distracteur) | TEMPORAL_RELWORDS complet | TEMPORAL_NATIVE complet |
|---|---|---|---|---|---|---|
| A | 129785 | 0 (0–0) | 0 (0–0) | 0 (0–0) | 0 (0–0) | 0 (0–0) |
| A+FI | 130873 | 25 (0–63) | 0 (0–0) | 0 (0–0) | 9 (0–22) | 4 (0–12) |
| Z0 (v2 reproduite) | 143247 | 100 (100–100) | 0 (0–0) | 0 (0–0) | 50 (50–50) | 50 (50–50) |
| Z0-p0 (v2 reproduite) | 143247 | 0 (0–0) | 0 (0–0) | 0 (0–0) | 0 (0–0) | 0 (0–0) |
| Z2 (v2 reproduite) | 166144 | 51 (0–100) | 0 (0–0) | 0 (0–0) | 24 (0–50) | 21 (0–48) |
| Z0R | 143247 | 100 (100–100) | 0 (0–0) | 0 (0–0) | 50 (50–50) | 50 (50–50) |
| Z2R | 166144 | 67 (0–100) | 1 (0–3) | 0 (0–0) | 34 (0–51) | 33 (0–50) |
| Z0RW | 143247 | 100 (100–100) | 100 (100–100) | 13 (0–40) | 70 (65–79) | 75 (70–84) |
| Z2RW | 166144 | 66 (29–94) | 57 (3–90) | 7 (0–15) | 42 (17–61) | 49 (27–69) |
| Z0RW-D | 143247 | 82 (46–100) | 83 (50–100) | 88 (65–100) | 85 (55–100) | 88 (65–100) |

## Étages sur TEMPORAL_NATIVE complet (forçage), selon l'ontologie fournie au test

| modèle | argument A | argument B | structure | opération (correcte) | opération PERMUTÉE | opération SUPPRIMÉE | calcul |
|---|---|---|---|---|---|---|---|
| A | 70 (46–86) | 42 (40–44) | 40 (40–40) | 22 (3–35) | 22 (3–35) | 22 (3–35) | 100 (100–100) |
| A+FI | 67 (51–89) | 55 (50–61) | 67 (40–80) | 28 (23–33) | 28 (23–33) | 28 (23–33) | 100 (100–100) |
| Z0 (v2 reproduite) | 84 (80–92) | 80 (80–80) | 80 (80–80) | 85 (79–88) | 0 (0–0) | 28 (21–39) | 100 (100–100) |
| Z0-p0 (v2 reproduite) | 90 (89–91) | 80 (80–80) | 40 (40–40) | 44 (23–65) | 44 (23–65) | 44 (23–65) | 100 (100–100) |
| Z2 (v2 reproduite) | 84 (79–94) | 69 (46–80) | 59 (40–79) | 61 (38–79) | 2 (0–7) | 30 (13–41) | 100 (100–100) |
| Z0R | 100 (100–100) | 93 (80–100) | 80 (80–80) | 81 (67–88) | 0 (0–0) | 13 (0–23) | 100 (100–100) |
| Z2R | 100 (100–100) | 80 (80–80) | 67 (40–80) | 58 (29–79) | 4 (0–7) | 11 (0–28) | 100 (100–100) |
| Z0RW | 100 (100–100) | 100 (100–100) | 90 (88–94) | 100 (100–100) | 0 (0–0) | 38 (33–45) | 100 (100–100) |
| Z2RW | 100 (100–100) | 94 (82–100) | 77 (64–88) | 88 (63–100) | 3 (0–9) | 15 (0–36) | 100 (100–100) |
| Z0RW-D | 100 (100–100) | 100 (100–100) | 100 (100–100) | 88 (65–100) | 0 (0–0) | 31 (29–33) | 100 (100–100) |

## V3b — jetons non familiers anonymisés au test (mêmes poids)

| modèle | S1 sans / avec | S3 sans / avec | NATIVE complet sans / avec | physique IID sans / avec |
|---|---|---|---|---|
| Z0R | 100 (100–100) / 100 (100–100) | 0 (0–0) / 0 (0–0) | 50 (50–50) / 50 (50–50) | 100 (100–100) / 100 (100–100) |
| Z2R | 67 (0–100) / 97 (94–100) | 1 (0–3) / 0 (0–0) | 33 (0–50) / 48 (44–50) | 100 (100–100) / 100 (100–100) |
| Z0RW | 100 (100–100) / 100 (100–100) | 100 (100–100) / 100 (100–100) | 75 (70–84) / 70 (70–70) | 100 (100–100) / 100 (100–100) |
| Z2RW | 66 (29–94) / 66 (29–94) | 57 (3–90) / 54 (7–90) | 49 (27–69) / 49 (25–69) | 100 (100–100) / 100 (100–100) |
| Z0RW-D | 82 (46–100) / 82 (46–100) | 83 (50–100) / 84 (53–100) | 88 (65–100) / 81 (65–100) | 100 (100–100) / 100 (100–100) |

## Contrôles

| modèle | physique IID | NO_COMPUTE | CONTROL_LOOKUP | physique AVEC jetons temporels |
|---|---|---|---|---|
| A | 100 (100–100) | 100 (99–100) | 83 (76–94) | 0 (0–0) |
| A+FI | 100 (100–100) | 100 (99–100) | 71 (59–85) | 23 (0–40) |
| Z0 (v2 reproduite) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) |
| Z0-p0 (v2 reproduite) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 0 (0–0) |
| Z2 (v2 reproduite) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 54 (6–94) |
| Z0R | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) |
| Z2R | 100 (100–100) | 82 (45–100) | 100 (100–100) | 69 (6–100) |
| Z0RW | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) |
| Z2RW | 100 (100–100) | 80 (51–100) | 100 (100–100) | 72 (61–94) |
| Z0RW-D | 100 (100–100) | 100 (100–100) | 100 (100–100) | 88 (65–100) |

## Verdict des critères pré-enregistrés (physique seul)

- **Z0R** : R1 (S3 ≥ 0,5 et S4 ≥ 0,5) NON SATISFAIT [S3 0.00, S4 0.00] ; R2 (RELWORDS ≥ 0,6 et NATIVE ≥ 0,6) NON SATISFAIT [0.50, 0.50] ; R3 (étages NATIVE ≥ 0,9) NON SATISFAIT ; R4 (op correcte ≥ 0,9 / permutée ≤ 0,3) NON SATISFAIT [0.81 / 0.00] ; R5 (S1 ≥ 0,95, min ≥ 0,90, IID phys ≥ 0,97) SATISFAIT [S1 1.00, min 1.00] ; R7 (aucune graine S1 < 0,90 ; V3b ne dégrade pas) SATISFAIT
- **Z2R** : R1 (S3 ≥ 0,5 et S4 ≥ 0,5) NON SATISFAIT [S3 0.01, S4 0.00] ; R2 (RELWORDS ≥ 0,6 et NATIVE ≥ 0,6) NON SATISFAIT [0.34, 0.33] ; R3 (étages NATIVE ≥ 0,9) NON SATISFAIT ; R4 (op correcte ≥ 0,9 / permutée ≤ 0,3) NON SATISFAIT [0.58 / 0.04] ; R5 (S1 ≥ 0,95, min ≥ 0,90, IID phys ≥ 0,97) NON SATISFAIT [S1 0.67, min 0.00] ; R7 (aucune graine S1 < 0,90 ; V3b ne dégrade pas) NON SATISFAIT
- **Z0RW** : R1 (S3 ≥ 0,5 et S4 ≥ 0,5) NON SATISFAIT [S3 1.00, S4 0.13] ; R2 (RELWORDS ≥ 0,6 et NATIVE ≥ 0,6) SATISFAIT [0.70, 0.75] ; R3 (étages NATIVE ≥ 0,9) NON SATISFAIT ; R4 (op correcte ≥ 0,9 / permutée ≤ 0,3) SATISFAIT [1.00 / 0.00] ; R5 (S1 ≥ 0,95, min ≥ 0,90, IID phys ≥ 0,97) SATISFAIT [S1 1.00, min 1.00] ; R7 (aucune graine S1 < 0,90 ; V3b ne dégrade pas) SATISFAIT
- **Z2RW** : R1 (S3 ≥ 0,5 et S4 ≥ 0,5) NON SATISFAIT [S3 0.57, S4 0.07] ; R2 (RELWORDS ≥ 0,6 et NATIVE ≥ 0,6) NON SATISFAIT [0.42, 0.49] ; R3 (étages NATIVE ≥ 0,9) NON SATISFAIT ; R4 (op correcte ≥ 0,9 / permutée ≤ 0,3) NON SATISFAIT [0.88 / 0.03] ; R5 (S1 ≥ 0,95, min ≥ 0,90, IID phys ≥ 0,97) NON SATISFAIT [S1 0.66, min 0.29] ; R7 (aucune graine S1 < 0,90 ; V3b ne dégrade pas) NON SATISFAIT
- **Z0RW-D** : R1 (S3 ≥ 0,5 et S4 ≥ 0,5) SATISFAIT [S3 0.83, S4 0.88] ; R2 (RELWORDS ≥ 0,6 et NATIVE ≥ 0,6) SATISFAIT [0.85, 0.88] ; R3 (étages NATIVE ≥ 0,9) NON SATISFAIT ; R4 (op correcte ≥ 0,9 / permutée ≤ 0,3) NON SATISFAIT [0.88 / 0.00] ; R5 (S1 ≥ 0,95, min ≥ 0,90, IID phys ≥ 0,97) NON SATISFAIT [S1 0.82, min 0.46] ; R7 (aucune graine S1 < 0,90 ; V3b ne dégrade pas) NON SATISFAIT
- **Attribution V4 (réécriture complète)** : S3(Z0RW) − S3(Z0 v2 reproduite) = +1.00 ; S3(Z0RW) − S3(Z0R, V3a) = +1.00 (seuil 0,20)
- **Attribution V3a** : S3(Z0R) − S3(Z0 v2 reproduite) = +0.00 (seuil 0,20)

# Régime principal (non-régression, composition, rappel)

| modèle | IID sans / avec V3b | NEW_SURFACE | COMPOSITIONAL (CEST-15 = 50) | CONTROL_LOOKUP | rappel AVEC mémoire | SANS mémoire |
|---|---|---|---|---|---|---|
| Z0 | 93 (80–100) / 93 (80–100) | 93 (78–100) | 18 (8–31) | 100 (100–100) | 49 (47–51) | 49 (47–51) |
| Z2 | 89 (88–90) / 89 (88–90) | 94 (93–94) | 7 (5–9) | 100 (100–100) | 99 (98–100) | 52 (51–53) |
| Z0RW | 80 (80–80) / 80 (80–80) | 79 (79–79) | 85 (71–100) | 100 (100–100) | 50 (49–51) | 50 (49–51) |
| Z2RW | 86 (79–90) / 86 (79–90) | 88 (79–94) | 54 (40–78) | 100 (100–100) | 74 (70–80) | 50 (48–53) |
- **Z0RW** : R5 (IID principal ≥ 0,97) NON SATISFAIT [0.800] ; R6 (COMPOSITIONAL ≥ 0,50) SATISFAIT [0.854]
- **Z2RW** : R5 (IID principal ≥ 0,97) NON SATISFAIT [0.863] ; R6 (COMPOSITIONAL ≥ 0,50) SATISFAIT [0.538]
