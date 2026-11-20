# Résultats — généralisation récursive, sélection relationnelle, réification, réutilisation

Critères : `RECURSIVE_GENERALIZATION_PREREGISTRATION.md`. 3 graines ; cellule : % moyen (min–max) ; 100 épisodes INÉDITS par cellule (graines réservées).

## A. Longueur de chaîne (entraînement : 1 transformation) — bout-en-bout libre

### PHYS

| variante | 1 étape | 2 étapes | 3 étapes | 4 étapes | 5 étapes |
|---|---|---|---|---|---|
| A_INITIAL | 100 (100–100) | 1 (0–2) | 11 (9–13) | 5 (5–6) | 5 (3–7) |
| A+FI | 100 (100–100) | 1 (0–2) | 7 (4–9) | 5 (3–7) | 2 (1–3) |
| Z0 | 100 (100–100) | 0 (0–0) | 10 (10–10) | 7 (7–7) | 5 (5–5) |
| Z0R | 100 (100–100) | 0 (0–0) | 10 (10–10) | 7 (7–7) | 5 (5–5) |
| Z0RW | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) |
| Z0RW-D | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) |
| Z0RW-N | 100 (100–100) | 0 (0–0) | 10 (10–10) | 7 (7–7) | 5 (5–5) |
| Z0RW-SV | 100 (100–100) | 0 (0–0) | 10 (10–10) | 7 (7–7) | 5 (5–5) |
| Z0RW-V | 100 (100–100) | 0 (0–0) | 10 (10–10) | 6 (3–7) | 5 (4–5) |

### TEMP_REL

| variante | 1 étape | 2 étapes | 3 étapes | 4 étapes | 5 étapes |
|---|---|---|---|---|---|
| A_INITIAL | 0 (0–0) | 18 (5–24) | 6 (1–8) | 7 (3–10) | 4 (1–7) |
| A+FI | 33 (0–80) | 13 (0–25) | 7 (0–10) | 6 (1–10) | 4 (0–7) |
| Z0 | 100 (100–100) | 0 (0–0) | 25 (25–25) | 11 (11–11) | 20 (20–20) |
| Z0R | 100 (100–100) | 0 (0–0) | 25 (25–25) | 11 (11–11) | 20 (20–20) |
| Z0RW | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) |
| Z0RW-D | 83 (50–100) | 76 (27–100) | 71 (13–100) | 68 (5–100) | 68 (4–100) |
| Z0RW-N | 100 (100–100) | 0 (0–0) | 25 (25–25) | 11 (11–11) | 20 (20–20) |
| Z0RW-SV | 100 (100–100) | 0 (0–0) | 25 (25–25) | 11 (11–11) | 20 (20–20) |
| Z0RW-V | 100 (100–100) | 0 (0–0) | 25 (25–25) | 11 (11–11) | 20 (20–20) |

### TEMP_NATIVE

| variante | 1 étape | 2 étapes | 3 étapes | 4 étapes | 5 étapes |
|---|---|---|---|---|---|
| A_INITIAL | 0 (0–0) | 15 (0–27) | 4 (0–7) | 6 (0–10) | 6 (0–11) |
| A+FI | 12 (0–36) | 10 (0–30) | 3 (1–7) | 5 (0–14) | 4 (0–11) |
| Z0 | 100 (100–100) | 0 (0–0) | 38 (38–38) | 7 (7–7) | 9 (9–9) |
| Z0R | 100 (100–100) | 0 (0–0) | 38 (38–38) | 7 (7–7) | 9 (9–9) |
| Z0RW | 100 (100–100) | 100 (100–100) | 96 (88–100) | 93 (78–100) | 92 (77–100) |
| Z0RW-D | 85 (56–100) | 73 (20–100) | 70 (11–100) | 68 (5–100) | 68 (5–100) |
| Z0RW-N | 100 (100–100) | 0 (0–0) | 38 (38–38) | 7 (7–7) | 9 (9–9) |
| Z0RW-SV | 100 (100–100) | 0 (0–0) | 38 (38–38) | 7 (7–7) | 9 (9–9) |
| Z0RW-V | 100 (100–100) | 2 (0–6) | 40 (38–44) | 8 (7–11) | 9 (9–9) |

### Détail par longueur — Z0RW (TEMP_NATIVE)

| longueur | étape exacte | argument A | argument B | opération | décision CONT./TERM. | nb d'étapes exact | arrêt prématuré | continuation inutile | dépendances valides | erreur de pointeur |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 0 (0–0) | 0 (0–0) | 100 (100–100) | 0 (0–0) |
| 2 | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 0 (0–0) | 0 (0–0) | 100 (100–100) | 0 (0–0) |
| 3 | 99 (97–100) | 100 (100–100) | 100 (100–100) | 99 (96–100) | 100 (100–100) | 100 (100–100) | 0 (0–0) | 0 (0–0) | 100 (100–100) | 0 (0–0) |
| 4 | 99 (96–100) | 100 (100–100) | 100 (100–100) | 98 (95–100) | 100 (100–100) | 100 (99–100) | 0 (0–1) | 0 (0–1) | 100 (100–100) | 0 (0–0) |
| 5 | 99 (96–100) | 100 (100–100) | 100 (100–100) | 98 (95–100) | 100 (100–100) | 100 (100–100) | 0 (0–0) | 0 (0–0) | 100 (100–100) | 0 (0–0) |

Décision CONTINUER/TERMINER par indice d'étape (toutes longueurs) : étape 1 : 100 (100–100) ; étape 2 : 100 (100–100) ; étape 3 : 100 (100–100) ; étape 4 : 100 (100–100) ; étape 5 : 100 (100–100) ; 

### Détail par longueur — Z0RW-D (TEMP_NATIVE)

| longueur | étape exacte | argument A | argument B | opération | décision CONT./TERM. | nb d'étapes exact | arrêt prématuré | continuation inutile | dépendances valides | erreur de pointeur |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 93 (78–100) | 100 (100–100) | 100 (100–100) | 85 (56–100) | 100 (100–100) | 85 (56–100) | 15 (0–44) | 15 (0–44) | 100 (100–100) | 0 (0–0) |
| 2 | 88 (64–100) | 100 (100–100) | 100 (100–100) | 82 (46–100) | 100 (100–100) | 82 (46–100) | 18 (0–54) | 18 (0–54) | 100 (100–100) | 0 (0–0) |
| 3 | 88 (63–100) | 100 (100–100) | 100 (100–100) | 84 (51–100) | 100 (100–100) | 82 (47–100) | 18 (0–53) | 18 (0–53) | 100 (100–100) | 0 (0–0) |
| 4 | 87 (62–100) | 100 (100–100) | 100 (100–100) | 84 (52–100) | 100 (100–100) | 82 (47–100) | 18 (0–53) | 18 (0–53) | 100 (100–100) | 0 (0–0) |
| 5 | 87 (61–100) | 100 (100–100) | 100 (100–100) | 84 (53–100) | 100 (100–100) | 82 (47–100) | 18 (0–53) | 18 (0–53) | 100 (100–100) | 0 (0–0) |

Décision CONTINUER/TERMINER par indice d'étape (toutes longueurs) : étape 1 : 100 (100–100) ; étape 2 : 100 (100–100) ; étape 3 : 100 (100–100) ; étape 4 : 100 (100–100) ; étape 5 : 100 (100–100) ; 

### Verdict des critères (variante A = Z0RW)

- L1 (e2e ≥ 0,70 aux longueurs 1–3, ≥ 0,50 aux longueurs 4–5) sur PHYS : **SATISFAIT** [L1=1.00 L2=1.00 L3=1.00 L4=1.00 L5=1.00 ]
- L1 (e2e ≥ 0,70 aux longueurs 1–3, ≥ 0,50 aux longueurs 4–5) sur TEMP_REL : **SATISFAIT** [L1=1.00 L2=1.00 L3=1.00 L4=1.00 L5=1.00 ]
- L1 (e2e ≥ 0,70 aux longueurs 1–3, ≥ 0,50 aux longueurs 4–5) sur TEMP_NATIVE : **SATISFAIT** [L1=1.00 L2=1.00 L3=0.96 L4=0.93 L5=0.92 ]
- L2 (décision ≥ 0,95 à chaque indice 1–5 ; indices 3–5 ≥ indice 2 − 0,05) : **SATISFAIT** [1.00 1.00 1.00 1.00 1.00]
- L3 (contrôle Z0RW-N à la longueur 3, TEMP_NATIVE ≤ 0,30) : **NON SATISFAIT** [0.38 contre A 0.96]
- L3 (contrôle Z0 à la longueur 3, TEMP_NATIVE ≤ 0,30) : **NON SATISFAIT** [0.38 contre A 0.96]
- L3 (contrôle A_INITIAL à la longueur 3, TEMP_NATIVE ≤ 0,30) : **SATISFAIT** [0.04 contre A 0.96]
- Rejet de « récursion apprise » si A < 0,50 à la longueur 3 : non rejetée [0.96]

## B. Sélection par les relations (longueurs 2 et 3 mélangées) — bout-en-bout libre

### PHYS

| variante | S-1 propre | S-2 + 1 distracteur | S-3 + distracteurs/sans rapport | S-4 chaînes concurrentes | S-5 branche fausse plus courte | S-6 branche fausse plus longue | S-7 relations transversales | S-8 cycles |
|---|---|---|---|---|---|---|---|---|
| Z0RW | 100 (100–100) | 0 (0–0) | 12 (12–12) | 0 (0–0) | 0 (0–0) | 1 (1–1) | 100 (100–100) | 9 (9–9) |
| Z0RW-D | 100 (100–100) | 100 (100–100) | 100 (100–100) | 0 (0–0) | 0 (0–0) | 1 (0–1) | 98 (93–100) | 6 (0–9) |
| Z0RW-N | 6 (6–6) | 6 (6–6) | 5 (5–5) | 8 (8–8) | 3 (3–3) | 9 (9–9) | 6 (6–6) | 10 (10–10) |
| Z0 | 6 (6–6) | 6 (6–6) | 5 (5–5) | 8 (8–8) | 3 (3–3) | 9 (9–9) | 6 (6–6) | 10 (10–10) |
| A_INITIAL | 4 (3–6) | 6 (4–7) | 7 (3–12) | 3 (2–5) | 3 (2–3) | 4 (2–6) | 5 (4–5) | 7 (6–9) |

Erreur de pointeur (mauvaise branche / distracteur choisi) :

| variante | S-1 | S-2 | S-3 | S-4 | S-5 | S-6 | S-7 | S-8 |
|---|---|---|---|---|---|---|---|---|
| Z0RW | 0 (0–0) | 0 (0–0) | 0 (0–0) | 0 (0–0) | 0 (0–0) | 0 (0–0) | 5 (4–5) | 0 (0–0) |
| Z0RW-D | 0 (0–0) | 0 (0–0) | 0 (0–0) | 0 (0–0) | 0 (0–0) | 0 (0–0) | 4 (0–11) | 0 (0–0) |

### TEMP_NATIVE

| variante | S-1 propre | S-2 + 1 distracteur | S-3 + distracteurs/sans rapport | S-4 chaînes concurrentes | S-5 branche fausse plus courte | S-6 branche fausse plus longue | S-7 relations transversales | S-8 cycles |
|---|---|---|---|---|---|---|---|---|
| Z0RW | 99 (96–100) | 2 (0–5) | 20 (12–24) | 13 (13–13) | 0 (0–0) | 9 (9–9) | 100 (99–100) | 28 (28–28) |
| Z0RW-D | 73 (18–100) | 75 (26–100) | 73 (20–100) | 4 (0–13) | 0 (0–0) | 3 (0–9) | 66 (19–100) | 9 (0–28) |
| Z0RW-N | 15 (15–15) | 14 (14–14) | 16 (16–16) | 14 (14–14) | 14 (14–14) | 9 (9–9) | 10 (9–11) | 14 (14–14) |
| Z0 | 15 (15–15) | 14 (14–14) | 16 (16–16) | 14 (14–14) | 14 (14–14) | 9 (9–9) | 10 (10–10) | 14 (14–14) |
| A_INITIAL | 11 (0–17) | 5 (0–8) | 9 (0–15) | 8 (0–12) | 11 (0–18) | 8 (0–13) | 7 (0–11) | 8 (0–13) |

Erreur de pointeur (mauvaise branche / distracteur choisi) :

| variante | S-1 | S-2 | S-3 | S-4 | S-5 | S-6 | S-7 | S-8 |
|---|---|---|---|---|---|---|---|---|
| Z0RW | 0 (0–0) | 0 (0–0) | 0 (0–0) | 0 (0–0) | 0 (0–0) | 0 (0–0) | 8 (5–11) | 0 (0–0) |
| Z0RW-D | 0 (0–0) | 0 (0–0) | 0 (0–0) | 0 (0–0) | 0 (0–0) | 0 (0–0) | 3 (0–8) | 0 (0–0) |

- **Z0RW / PHYS** : S1 (S-1 ≥ 0,70) SATISFAIT [1.00] ; S2 (S-2..S-6 ≥ 0,60 ; ne s'applique qu'à Z0RW-D) NON SATISFAIT [S-2=0.00 S-3=0.12 S-4=0.00 S-5=0.00 S-6=0.01 ] ; S4 (S-7, S-8 ≥ S-1 − 0,10) NON SATISFAIT
- **Z0RW / TEMP_NATIVE** : S1 (S-1 ≥ 0,70) SATISFAIT [0.99] ; S2 (S-2..S-6 ≥ 0,60 ; ne s'applique qu'à Z0RW-D) NON SATISFAIT [S-2=0.02 S-3=0.20 S-4=0.13 S-5=0.00 S-6=0.09 ] ; S4 (S-7, S-8 ≥ S-1 − 0,10) NON SATISFAIT
- **Z0RW-D / PHYS** : S1 (S-1 ≥ 0,70) SATISFAIT [1.00] ; S2 (S-2..S-6 ≥ 0,60 ; ne s'applique qu'à Z0RW-D) NON SATISFAIT [S-2=1.00 S-3=1.00 S-4=0.00 S-5=0.00 S-6=0.01 ] ; S4 (S-7, S-8 ≥ S-1 − 0,10) NON SATISFAIT
- **Z0RW-D / TEMP_NATIVE** : S1 (S-1 ≥ 0,70) SATISFAIT [0.73] ; S2 (S-2..S-6 ≥ 0,60 ; ne s'applique qu'à Z0RW-D) NON SATISFAIT [S-2=0.75 S-3=0.73 S-4=0.04 S-5=0.00 S-6=0.03 ] ; S4 (S-7, S-8 ≥ S-1 − 0,10) NON SATISFAIT
- **S3 (hypothèse du raccourci : Z0RW sans corpus à distracteurs, S-2 ≤ 0,30)** : TEMP_NATIVE 0.02, PHYS 0.00 → hypothèse SOUTENUE

## B'. Tests contrefactuels (sans réentraînement)

| variante | domaine | CF-1 identités permutées : accord de la trace | CF-2 relations permutées : B conforme à la NOUVELLE structure | CF-2 : accord avec la sélection d'ORIGINE | CF-3 concepts sans relation ajoutés : conclusion stable | CF-4 relation supprimée : arrêt à la rupture |
|---|---|---|---|---|---|---|
| Z0RW | PHYS | 100 (100–100) | 100 (100–100) | 0 (0–0) | 100 (100–100) | 0 (0–0) |
| Z0RW | TEMP_NATIVE | 100 (100–100) | 100 (100–100) | 0 (0–0) | 98 (95–100) | 1 (0–4) |
| Z0RW-D | PHYS | 100 (100–100) | 100 (100–100) | 0 (0–0) | 100 (100–100) | 67 (50–100) |
| Z0RW-D | TEMP_NATIVE | 100 (99–100) | 100 (100–100) | 0 (0–0) | 99 (98–100) | 67 (50–100) |
| Z0RW-N | PHYS | 98 (93–100) | 58 (58–58) | 58 (58–58) | 100 (100–100) | 100 (100–100) |
| Z0RW-N | TEMP_NATIVE | 86 (63–100) | 58 (58–58) | 56 (52–58) | 100 (100–100) | 100 (100–100) |
| Z0 | PHYS | 100 (100–100) | 58 (58–58) | 25 (0–58) | 100 (100–100) | 100 (100–100) |
| Z0 | TEMP_NATIVE | 85 (58–100) | 58 (58–58) | 39 (0–58) | 100 (100–100) | 100 (100–100) |
| A_INITIAL | PHYS | 27 (2–60) | 49 (46–52) | 94 (91–97) | 99 (98–100) | 100 (100–100) |
| A_INITIAL | TEMP_NATIVE | 9 (4–14) | 32 (29–36) | 100 (100–100) | 79 (76–84) | 0 (0–0) |
- **Z0RW / PHYS** : CF-1 ≥ 0,95 SATISFAIT [1.00] ; CF-2 (≥ 0,80 et ≤ 0,30) SATISFAIT [1.00 / 0.00] ; CF-3 ≥ 0,95 SATISFAIT [1.00] ; CF-4 ≥ 0,70 NON SATISFAIT [0.00]
- **Z0RW / TEMP_NATIVE** : CF-1 ≥ 0,95 SATISFAIT [1.00] ; CF-2 (≥ 0,80 et ≤ 0,30) SATISFAIT [1.00 / 0.00] ; CF-3 ≥ 0,95 SATISFAIT [0.98] ; CF-4 ≥ 0,70 NON SATISFAIT [0.01]
- **Z0RW-D / PHYS** : CF-1 ≥ 0,95 SATISFAIT [1.00] ; CF-2 (≥ 0,80 et ≤ 0,30) SATISFAIT [1.00 / 0.00] ; CF-3 ≥ 0,95 SATISFAIT [1.00] ; CF-4 ≥ 0,70 NON SATISFAIT [0.67]
- **Z0RW-D / TEMP_NATIVE** : CF-1 ≥ 0,95 SATISFAIT [1.00] ; CF-2 (≥ 0,80 et ≤ 0,30) SATISFAIT [1.00 / 0.00] ; CF-3 ≥ 0,95 SATISFAIT [0.99] ; CF-4 ≥ 0,70 NON SATISFAIT [0.67]

## C. Réification et réutilisation

### Expériences A et B — propriétés de la pensée réifiée (TEMP_NATIVE, forçage)

| variante | embedding fini | variance inter-épisodes (écart-type moyen) | emplacement NUM décodable | emplacement UNITÉ décodable | provenance | dépendances DERIVED | relations héritées | masse d'attention sur le résultat | attention ≥ 0,9 | résultat utilisé comme argument A (exact) |
|---|---|---|---|---|---|---|---|---|---|---|
| Z0RW | 100 (100–100) | 0.462 | 3 (0–8) | 19 (0–58) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) |
| Z0RW-N | 100 (100–100) | 0.467 | 3 (0–8) | 16 (0–48) | 100 (100–100) | 100 (100–100) | n/a | 100 (99–100) | 100 (100–100) | 100 (100–100) |
| Z0RW-SV | 100 (100–100) | 0.218 | 3 (0–8) | 30 (0–81) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) |
| Z0RW-V | 100 (100–100) | 0.238 | 0 (0–0) | 8 (0–25) | 100 (100–100) | 100 (100–100) | n/a | 100 (100–100) | 100 (100–100) | 100 (100–100) |

### Expérience C — interventions causales sur la pensée réifiée (forçage ; changement = au moins une décision ≠ contrôle aux étapes suivant la création du résultat ; e2e = bout-en-bout libre sous intervention)

### PHYS

| variante | NONE e2e | vecteur annulé : changement / e2e | vecteur incompatible : changement / e2e | structure retirée : changement / e2e | structure d'un autre fait : changement / e2e | vecteur incompatible + structure autre : changement / e2e | restauration identique |
|---|---|---|---|---|---|---|---|
| Z0RW | 100 (100–100) | 0 (0–0) / 100 (100–100) | 0 (0–0) / 100 (100–100) | 74 (23–100) / 33 (0–100) | 100 (100–100) / 0 (0–1) | 100 (100–100) / 0 (0–1) | 100 (100–100) |
| Z0RW-N | 4 (4–4) | 0 (0–0) / 4 (4–4) | 0 (0–0) / 4 (4–4) | 0 (0–0) / 4 (4–4) | 0 (0–0) / 4 (4–4) | 0 (0–0) / 4 (4–4) | 100 (100–100) |
| Z0RW-SV | 4 (4–4) | 100 (100–100) / 0 (0–0) | 100 (100–100) / 17 (0–50) | 18 (0–48) / 4 (3–4) | 25 (0–71) / 3 (2–4) | 100 (100–100) / 0 (0–0) | 100 (100–100) |
| Z0RW-V | 4 (4–5) | 100 (100–100) / 0 (0–0) | 100 (100–100) / 2 (0–5) | 0 (0–0) / 4 (4–5) | 0 (0–0) / 4 (4–5) | 100 (100–100) / 2 (0–5) | 100 (100–100) |

### TEMP_NATIVE

| variante | NONE e2e | vecteur annulé : changement / e2e | vecteur incompatible : changement / e2e | structure retirée : changement / e2e | structure d'un autre fait : changement / e2e | vecteur incompatible + structure autre : changement / e2e | restauration identique |
|---|---|---|---|---|---|---|---|
| Z0RW | 97 (92–100) | 0 (0–0) / 97 (92–100) | 0 (0–0) / 97 (92–100) | 90 (69–100) / 12 (0–37) | 100 (100–100) / 1 (0–1) | 100 (100–100) / 1 (0–1) | 100 (100–100) |
| Z0RW-N | 12 (12–12) | 0 (0–0) / 12 (12–12) | 0 (0–0) / 12 (12–12) | 0 (0–0) / 12 (12–12) | 0 (0–0) / 12 (12–12) | 0 (0–0) / 12 (12–12) | 100 (100–100) |
| Z0RW-SV | 12 (12–12) | 100 (100–100) / 0 (0–0) | 100 (100–100) / 37 (12–50) | 0 (0–0) / 12 (12–12) | 0 (0–0) / 12 (12–12) | 100 (100–100) / 0 (0–1) | 100 (100–100) |
| Z0RW-V | 14 (12–18) | 100 (100–100) / 5 (0–15) | 100 (100–100) / 6 (0–18) | 0 (0–0) / 14 (12–18) | 0 (0–0) / 14 (12–18) | 100 (100–100) / 6 (0–18) | 100 (100–100) |

- **Z0RW** : changement maximal par intervention VECTEUR 0.00 ; par intervention STRUCTURE 1.00
- **Z0RW-SV** : changement maximal par intervention VECTEUR 1.00 ; par intervention STRUCTURE 0.00
- **Z0RW-V** : changement maximal par intervention VECTEUR 1.00 ; par intervention STRUCTURE 0.00
- R-H1 (A : structure ≥ 0,50, vecteur ≤ 0,05) : SATISFAIT ; R-H2 (V : e2e longueur 2 ≥ 0,70 ET vecteur incompatible ≥ 0,50) : NON SATISFAIT [e2e 0.02 ; changement 1.00] ; rejet « vecteur utilisé » (vecteur < 0,05 pour C ET V) : au moins un canal vectoriel est utilisé [C 1.00, V 1.00]

## D. Réutilisation entre épisodes (Z2RW, jeu CONVENTION d'origine, poids figés)

| condition | surface connue (TRAIN) | surface différente (NEW) |
|---|---|---|
| M0 mémoire intacte | 89 (80–100) | 82 (67–100) |
| M1 mémoire désactivée | 51 (43–60) | 52 (45–55) |
| M2 concept NON pertinent (calcul explicite sans rapport) | 51 (48–55) | 49 (45–52) |
| M3 relations modifiées (focale sans lien avec le graphe) | 78 (53–100) | 78 (55–100) |
| M4 contenu modifié (convention OPPOSÉE) | 11 (0–22) | 19 (0–33) |

Somme des variations de poids : 0.0e+00 (doit être 0).

- M-H1 : M0 ≥ 0,85 **SATISFAIT** [0.86] ; M1 ≤ 0,60 **SATISFAIT** [0.51] ; M2 ≤ 0,60 **SATISFAIT** [0.50] ; M3 ≤ 0,60 **NON SATISFAIT** [0.78] ; M4 ≤ 0,30 **SATISFAIT** [0.15]
- Rejet (M2 ou M3 ≥ 0,80) : non
