# Évolution minimale de RCRN : résultats (critères pré-enregistrés)

Régime physique seul, 3 graines, mêmes données/budget (24 epochs, n=500). Cellules : % moyen (min–max). Jeux de test d'origine inchangés.

## Étages sur S1 (chaîne de 1, sans distracteur modificateur — critère principal)

| modèle | paramètres | argument A | argument B | structure | opération | calcul | bout-en-bout |
|---|---|---|---|---|---|---|---|
| A | 129785 | 85 (69–96) | 57 (50–63) | 50 (50–50) | 79 (63–91) | 100 (100–100) | 0 (0–0) |
| C | 152682 | 82 (76–90) | 79 (50–99) | 63 (51–81) | 77 (71–80) | 100 (100–100) | 14 (0–37) |
| A+SM | 129785 | 80 (69–93) | 65 (50–87) | 51 (50–53) | 81 (74–91) | 100 (100–100) | 2 (0–3) |
| A+FI | 130873 | 79 (54–94) | 88 (74–100) | 81 (50–100) | 95 (86–100) | 100 (100–100) | 25 (0–63) |
| A+FI+SM | 130873 | 81 (53–97) | 100 (100–100) | 72 (50–100) | 85 (54–100) | 100 (100–100) | 7 (0–14) |

## Bout-en-bout et étages sur S2

| modèle | argument A | argument B | structure | opération | bout-en-bout |
|---|---|---|---|---|---|
| A | 77 (50–90) | 54 (50–57) | 51 (50–53) | 71 (33–93) | 0 (0–0) |
| C | 76 (60–87) | 70 (50–83) | 68 (50–97) | 51 (20–80) | 18 (0–40) |
| A+SM | 71 (57–80) | 59 (50–70) | 51 (50–53) | 80 (67–100) | 2 (0–7) |
| A+FI | 66 (50–97) | 84 (60–100) | 82 (50–100) | 84 (53–100) | 0 (0–0) |
| A+FI+SM | 68 (50–100) | 94 (83–100) | 72 (50–100) | 76 (27–100) | 0 (0–0) |

## Bout-en-bout et étages sur S3

| modèle | argument A | argument B | structure | opération | bout-en-bout |
|---|---|---|---|---|---|
| A | 76 (63–84) | 37 (33–40) | 34 (33–34) | 66 (38–80) | 0 (0–0) |
| C | 70 (63–78) | 43 (33–56) | 44 (33–59) | 59 (42–82) | 0 (0–0) |
| A+SM | 74 (72–76) | 39 (33–47) | 37 (33–40) | 67 (47–78) | 0 (0–0) |
| A+FI | 74 (61–81) | 49 (40–63) | 55 (33–67) | 61 (45–87) | 0 (0–0) |
| A+FI+SM | 76 (60–90) | 52 (47–58) | 47 (33–67) | 43 (25–53) | 0 (0–0) |

## Bout-en-bout et étages sur S4

| modèle | argument A | argument B | structure | opération | bout-en-bout |
|---|---|---|---|---|---|
| A | 67 (48–78) | 36 (33–38) | 33 (33–33) | 67 (35–83) | 0 (0–0) |
| C | 58 (53–67) | 42 (33–48) | 46 (33–65) | 54 (38–75) | 0 (0–0) |
| A+SM | 66 (60–75) | 39 (30–55) | 36 (33–40) | 71 (53–83) | 0 (0–0) |
| A+FI | 59 (47–78) | 47 (37–58) | 54 (33–67) | 61 (48–85) | 0 (0–0) |
| A+FI+SM | 62 (50–80) | 51 (45–55) | 49 (33–67) | 42 (18–57) | 0 (0–0) |

## Bout-en-bout et étages sur ALL (TEMPORAL_RELWORDS complet, métrique d'origine)

| modèle | argument A | argument B | structure | opération | bout-en-bout |
|---|---|---|---|---|---|
| A | 76 (60–85) | 44 (40–47) | 40 (40–41) | 70 (43–84) | 0 (0–0) |
| C | 71 (66–80) | 56 (40–69) | 53 (40–71) | 61 (52–79) | 8 (2–19) |
| A+SM | 73 (68–79) | 49 (39–63) | 43 (40–45) | 72 (57–82) | 1 (1–1) |
| A+FI | 71 (56–86) | 64 (53–77) | 66 (40–80) | 71 (56–91) | 9 (0–22) |
| A+FI+SM | 73 (54–87) | 70 (70–71) | 58 (40–80) | 56 (30–70) | 2 (0–5) |

## Contrôles (non-régression, anti-raccourci)

| modèle | physique IID (bout-en-bout) | NO_COMPUTE | CONTROL_LOOKUP | physique AVEC jetons temporels (sens inverse) |
|---|---|---|---|---|
| A | 100 (100–100) | 100 (99–100) | 83 (76–94) | 0 (0–0) |
| C | 100 (100–100) | 98 (96–100) | 87 (84–91) | 18 (0–33) |
| A+SM | 100 (100–100) | 98 (95–100) | 80 (76–83) | 3 (0–5) |
| A+FI | 100 (100–100) | 100 (99–100) | 71 (59–85) | 23 (0–40) |
| A+FI+SM | 100 (100–100) | 98 (96–100) | 76 (65–91) | 8 (3–15) |

## Verdict des critères pré-enregistrés

- **A+SM** : P1 (S1 ≥ 0,60 et ≥ meilleure baseline 0.14 + 0,40) NON SATISFAIT [S1 = 0.02] ; P2 (étages ≥ 0,90) NON SATISFAIT ; P3 (IID physique ≥ 0,97) SATISFAIT [1.00]
- **A+FI** : P1 (S1 ≥ 0,60 et ≥ meilleure baseline 0.14 + 0,40) NON SATISFAIT [S1 = 0.25] ; P2 (étages ≥ 0,90) NON SATISFAIT ; P3 (IID physique ≥ 0,97) SATISFAIT [1.00]
- **A+FI+SM** : P1 (S1 ≥ 0,60 et ≥ meilleure baseline 0.14 + 0,40) NON SATISFAIT [S1 = 0.07] ; P2 (étages ≥ 0,90) NON SATISFAIT ; P3 (IID physique ≥ 0,97) SATISFAIT [1.00]
- **P4 attribution** : SM +0.02 (ne contribue pas) ; FI +0.25 (contribue) ; synergie -0.18 (pas de synergie) (seuil 0,10 chacun)

## Non-régression en régime principal (jeux de test d'origine, bout-en-bout libre, %)

| modèle | IID | NEW_SURFACE | COMPOSITIONAL (critère CEST-15 = 50) | CONTROL_LOOKUP | CONTROL_COMPUTE |
|---|---|---|---|---|---|
| A | 100 (99–100) | 82 (77–88) | 40 (38–42) | 100 (100–100) | 100 (100–100) |
| C | 97 (90–100) | 77 (74–82) | 38 (38–38) | 100 (100–100) | 100 (100–100) |
| A+SM | 100 (100–100) | 78 (75–81) | 45 (38–57) | 100 (100–100) | 100 (100–100) |
| A+FI | 100 (100–100) | 91 (89–93) | 42 (29–50) | 100 (100–100) | 100 (100–100) |
| A+FI+SM | 100 (100–100) | 98 (93–100) | 46 (35–53) | 100 (100–100) | 100 (100–100) |
- P3 régime principal, A+SM : IID ≥ 0,97 → SATISFAIT [1.000]
- P3 régime principal, A+FI : IID ≥ 0,97 → SATISFAIT [1.000]
- P3 régime principal, A+FI+SM : IID ≥ 0,97 → SATISFAIT [1.000]
