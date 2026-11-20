# V3 — raisonnement récursif et jetons non familiers (critères pré-enregistrés, amendement 3)

Physique seul, 3 graines, 24 epochs, n = 500. Cellule : % moyen (min–max).

## Longueur de chaîne et jeux complets (bout-en-bout libre)

| modèle | paramètres | S1 | S3 (chaîne 2) | S4 (chaîne 2 + distracteur) | TEMPORAL_RELWORDS complet | TEMPORAL_NATIVE complet |
|---|---|---|---|---|---|---|
| A | 129785 | 0 (0–0) | 0 (0–0) | 0 (0–0) | 0 (0–0) | 0 (0–0) |
| A+FI | 130873 | 25 (0–63) | 0 (0–0) | 0 (0–0) | 9 (0–22) | 4 (0–12) |
| Z0 (v2 reproduite) | 143247 | 100 (100–100) | 0 (0–0) | 0 (0–0) | 50 (50–50) | 50 (50–50) |
| Z0-p0 (v2 reproduite) | 143247 | 0 (0–0) | 0 (0–0) | 0 (0–0) | 0 (0–0) | 0 (0–0) |
| Z2 (v2 reproduite) | 166144 | 72 (17–100) | 0 (0–0) | 0 (0–0) | 39 (18–50) | 43 (29–50) |
| Z0R | 143247 | 100 (100–100) | 0 (0–0) | 0 (0–0) | 49 (46–50) | 49 (46–50) |
| Z2R | 166144 | 100 (100–100) | 0 (0–0) | 0 (0–0) | 50 (50–50) | 50 (50–50) |
| Z0RW | 143247 | 100 (100–100) | 0 (0–0) | 0 (0–0) | 50 (50–50) | 50 (50–50) |
| Z2RW | 166144 | 100 (100–100) | 7 (0–20) | 0 (0–0) | 47 (42–50) | 47 (40–50) |

## Étages sur TEMPORAL_NATIVE complet (forçage), selon l'ontologie fournie au test

| modèle | argument A | argument B | structure | opération (correcte) | opération PERMUTÉE | opération SUPPRIMÉE | calcul |
|---|---|---|---|---|---|---|---|
| A | 70 (46–86) | 42 (40–44) | 40 (40–40) | 22 (3–35) | 22 (3–35) | 22 (3–35) | 100 (100–100) |
| A+FI | 67 (51–89) | 55 (50–61) | 67 (40–80) | 28 (23–33) | 28 (23–33) | 28 (23–33) | 100 (100–100) |
| Z0 (v2 reproduite) | 90 (89–91) | 80 (80–80) | 80 (80–80) | 68 (67–69) | 0 (0–0) | 14 (1–23) | 100 (100–100) |
| Z0-p0 (v2 reproduite) | 90 (89–91) | 80 (80–80) | 40 (40–40) | 44 (23–65) | 44 (23–65) | 44 (23–65) | 100 (100–100) |
| Z2 (v2 reproduite) | 90 (90–91) | 80 (80–80) | 75 (66–80) | 65 (62–67) | 4 (0–7) | 18 (2–43) | 100 (100–100) |
| Z0R | 90 (88–91) | 80 (80–80) | 80 (80–80) | 66 (61–70) | 0 (0–0) | 15 (0–23) | 100 (100–100) |
| Z2R | 90 (90–90) | 80 (80–80) | 80 (80–80) | 67 (67–67) | 2 (0–6) | 6 (0–17) | 100 (100–100) |
| Z0RW | 100 (100–100) | 80 (80–80) | 80 (80–80) | 67 (67–69) | 0 (0–0) | 15 (1–23) | 100 (100–100) |
| Z2RW | 100 (100–100) | 86 (80–95) | 82 (80–86) | 65 (63–67) | 1 (0–3) | 2 (0–4) | 100 (100–100) |

## V3b — jetons non familiers anonymisés au test (mêmes poids)

| modèle | S1 sans / avec | S3 sans / avec | NATIVE complet sans / avec | physique IID sans / avec |
|---|---|---|---|---|
| Z0R | 100 (100–100) / 100 (100–100) | 0 (0–0) / 0 (0–0) | 49 (46–50) / 49 (46–50) | 100 (100–100) / 100 (100–100) |
| Z2R | 100 (100–100) / 100 (100–100) | 0 (0–0) / 0 (0–0) | 50 (50–50) / 50 (50–50) | 100 (100–100) / 100 (100–100) |
| Z0RW | 100 (100–100) / 100 (100–100) | 0 (0–0) / 0 (0–0) | 50 (50–50) / 50 (49–50) | 100 (100–100) / 100 (100–100) |
| Z2RW | 100 (100–100) / 100 (100–100) | 7 (0–20) / 7 (0–20) | 47 (40–50) / 47 (42–50) | 100 (100–100) / 100 (100–100) |

## Contrôles

| modèle | physique IID | NO_COMPUTE | CONTROL_LOOKUP | physique AVEC jetons temporels |
|---|---|---|---|---|
| A | 100 (100–100) | 100 (99–100) | 83 (76–94) | 0 (0–0) |
| A+FI | 100 (100–100) | 100 (99–100) | 71 (59–85) | 23 (0–40) |
| Z0 (v2 reproduite) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) |
| Z0-p0 (v2 reproduite) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 0 (0–0) |
| Z2 (v2 reproduite) | 100 (100–100) | 80 (49–100) | 100 (100–100) | 77 (30–100) |
| Z0R | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) |
| Z2R | 100 (100–100) | 98 (95–100) | 100 (100–100) | 100 (100–100) |
| Z0RW | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) |
| Z2RW | 100 (100–100) | 99 (98–100) | 100 (99–100) | 100 (100–100) |

## Verdict des critères pré-enregistrés (physique seul)

- **Z0R** : R1 (S3 ≥ 0,5 et S4 ≥ 0,5) NON SATISFAIT [S3 0.00, S4 0.00] ; R2 (RELWORDS ≥ 0,6 et NATIVE ≥ 0,6) NON SATISFAIT [0.49, 0.49] ; R3 (étages NATIVE ≥ 0,9) NON SATISFAIT ; R4 (op correcte ≥ 0,9 / permutée ≤ 0,3) NON SATISFAIT [0.66 / 0.00] ; R5 (S1 ≥ 0,95, min ≥ 0,90, IID phys ≥ 0,97) SATISFAIT [S1 1.00, min 1.00] ; R7 (aucune graine S1 < 0,90 ; V3b ne dégrade pas) SATISFAIT
- **Z2R** : R1 (S3 ≥ 0,5 et S4 ≥ 0,5) NON SATISFAIT [S3 0.00, S4 0.00] ; R2 (RELWORDS ≥ 0,6 et NATIVE ≥ 0,6) NON SATISFAIT [0.50, 0.50] ; R3 (étages NATIVE ≥ 0,9) NON SATISFAIT ; R4 (op correcte ≥ 0,9 / permutée ≤ 0,3) NON SATISFAIT [0.67 / 0.02] ; R5 (S1 ≥ 0,95, min ≥ 0,90, IID phys ≥ 0,97) SATISFAIT [S1 1.00, min 1.00] ; R7 (aucune graine S1 < 0,90 ; V3b ne dégrade pas) SATISFAIT
- **Z0RW** : R1 (S3 ≥ 0,5 et S4 ≥ 0,5) NON SATISFAIT [S3 0.00, S4 0.00] ; R2 (RELWORDS ≥ 0,6 et NATIVE ≥ 0,6) NON SATISFAIT [0.50, 0.50] ; R3 (étages NATIVE ≥ 0,9) NON SATISFAIT ; R4 (op correcte ≥ 0,9 / permutée ≤ 0,3) NON SATISFAIT [0.67 / 0.00] ; R5 (S1 ≥ 0,95, min ≥ 0,90, IID phys ≥ 0,97) SATISFAIT [S1 1.00, min 1.00] ; R7 (aucune graine S1 < 0,90 ; V3b ne dégrade pas) SATISFAIT
- **Z2RW** : R1 (S3 ≥ 0,5 et S4 ≥ 0,5) NON SATISFAIT [S3 0.07, S4 0.00] ; R2 (RELWORDS ≥ 0,6 et NATIVE ≥ 0,6) NON SATISFAIT [0.47, 0.47] ; R3 (étages NATIVE ≥ 0,9) NON SATISFAIT ; R4 (op correcte ≥ 0,9 / permutée ≤ 0,3) NON SATISFAIT [0.65 / 0.01] ; R5 (S1 ≥ 0,95, min ≥ 0,90, IID phys ≥ 0,97) SATISFAIT [S1 1.00, min 1.00] ; R7 (aucune graine S1 < 0,90 ; V3b ne dégrade pas) SATISFAIT
- **Attribution V4 (réécriture complète)** : S3(Z0RW) − S3(Z0 v2 reproduite) = +0.00 ; S3(Z0RW) − S3(Z0R, V3a) = +0.00 (seuil 0,20)
- **Attribution V3a** : S3(Z0R) − S3(Z0 v2 reproduite) = +0.00 (seuil 0,20)
