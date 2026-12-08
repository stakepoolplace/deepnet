# REPORT V21 — MLC-GEN : généralisation associative au-delà des longueurs d'entraînement — 2026-12-06
Protocole : `PROTOCOL_V21_MLCGEN.md` puis `PREREGISTRATION_V21_MLCGEN.md` (`freeze-mlcgen.txt`).
- Essai technique déclaré (graine 91, `mlcs/gendiag/tech_*`).
- Confirmation : 24 exécutions, graines 101–106, journaux `mlcs/gendiag/P1/`, analyse `mlcs/gendiag/analyze.py`, synthèse `mlcs/gendiag/summary.txt`.
- Objectif d'entraînement G1/M3, 1 500 mises à jour, np 2–5 à l'entraînement ; np 6–8 jamais vus.

## Résultats agrégés (min–max sur 6 graines)
| mode | maîtrise (maj.) | np5 | np6 | np7 | np8 | longueur seule L28/L32/L40 | décalage o16/o32 | distracteurs d3 | distance f16 | stabilité σ0,03 |
|---|---|---|---|---|---|---|---|---|---|---|
| ABS-BASE (n=6) | [500, 500, 500, 500, 500, 500] | 1.00–1.00 | 0.29–0.47 | 0.31–0.40 | 0.27–0.41 | 0.42–0.61 / 0.45–0.72 / 0.43–0.59 | 0.29–0.37 / 0.28–0.40 | 0.27–0.38 | 0.37–0.89 | 1.00–1.00 |
| OFF-BASE (n=6) | [-1, -1, -1, 1000, 1250, 1250] | 0.65–1.00 | 0.69–1.00 | 0.52–0.99 | 0.58–0.99 | 0.80–1.00 / 0.73–1.00 / 0.66–1.00 | 0.77–1.00 / 0.76–1.00 | 0.71–1.00 | 0.73–1.00 | 0.79–1.00 |
| NOPE-BASE (n=6) | [-1, -1, 750, 750, 750, 1250] | 0.81–1.00 | 0.69–1.00 | 0.64–1.00 | 0.61–1.00 | 0.92–1.00 / 0.93–1.00 / 0.90–1.00 | 0.83–1.00 / 0.85–1.00 | 0.81–1.00 | 0.79–1.00 | 0.82–1.00 |
| ABS-VAR (n=6) | [750, 750, 750, 750, 1000, 1250] | 1.00–1.00 | 0.96–1.00 | 0.95–0.99 | 0.54–0.88 | 0.99–1.00 / 0.98–1.00 / 1.00–1.00 | 0.54–0.71 / 0.36–0.43 | 0.48–0.98 | 0.98–1.00 | 1.00–1.00 |

G1 ABS-BASE: np6-8 ≥ 0,90 dans 0/6 → non
G1 OFF-BASE: np6-8 ≥ 0,90 dans 2/6 → non
G1 NOPE-BASE: np6-8 ≥ 0,90 dans 3/6 → non
G1 ABS-VAR: np6-8 ≥ 0,90 dans 0/6 → non
G2 attribution positionnelle : ABS L28/32 [0.53, 0.48, 0.61, 0.51, 0.47, 0.46] ; OFF [1.0, 0.78, 1.0, 0.82, 0.94, 0.99] ; NOPE [0.99, 1.0, 0.93, 1.0, 0.96, 1.0] → non satisfait
G3 OFF-BASE: np8 − np5 médiane -0.094 → non
G3 NOPE-BASE: np8 − np5 médiane -0.046 → satisfait

## Par graine (maîtrise np3–5 en mises à jour, −1 = non atteinte en 1 500 ; np5/np6/np7/np8 ; longueur seule L28/L32 avec 3 paires)
| exécution | maîtrise | np5 np6 np7 np8 | L28 L32 |
|---|---|---|---|
| OFF_BASE_s101 | 1000 | 0.993 0.997 0.980 0.977  | 1.000 1.000  |
| OFF_BASE_s102 | -1 | 0.817 0.747 0.727 0.640  | 0.837 0.727  |
| OFF_BASE_s103 | 1250 | 0.997 1.000 0.990 0.990  | 1.000 1.000  |
| OFF_BASE_s104 | -1 | 0.650 0.687 0.520 0.583  | 0.800 0.843  |
| OFF_BASE_s105 | -1 | 0.913 0.870 0.863 0.790  | 0.933 0.947  |
| OFF_BASE_s106 | 1250 | 1.000 0.993 0.933 0.880  | 0.997 0.993  |
| NOPE_BASE_s101 | 750 | 0.953 0.950 0.930 0.870  | 0.990 0.987  |
| NOPE_BASE_s102 | 750 | 1.000 0.997 0.990 0.990  | 1.000 1.000  |
| NOPE_BASE_s103 | -1 | 0.807 0.690 0.640 0.610  | 0.923 0.930  |
| NOPE_BASE_s104 | 1250 | 1.000 0.997 0.997 0.993  | 1.000 1.000  |
| NOPE_BASE_s105 | -1 | 0.887 0.803 0.797 0.693  | 0.963 0.967  |
| NOPE_BASE_s106 | 750 | 1.000 1.000 1.000 0.997  | 1.000 0.997  |
| ABS_BASE_s101 | 500 | 1.000 0.467 0.347 0.377  | 0.613 0.447  |
| ABS_BASE_s102 | 500 | 1.000 0.413 0.310 0.267  | 0.497 0.467  |
| ABS_BASE_s103 | 500 | 1.000 0.287 0.400 0.413  | 0.500 0.720  |
| ABS_BASE_s104 | 500 | 1.000 0.337 0.340 0.280  | 0.487 0.530  |
| ABS_BASE_s105 | 500 | 1.000 0.313 0.397 0.337  | 0.460 0.490  |
| ABS_BASE_s106 | 500 | 1.000 0.330 0.313 0.330  | 0.423 0.497  |
| ABS_VAR_s101 | 750 | 1.000 0.993 0.987 0.677  | 0.997 1.000  |
| ABS_VAR_s102 | 750 | 1.000 0.977 0.973 0.877  | 1.000 1.000  |
| ABS_VAR_s103 | 1000 | 1.000 0.960 0.953 0.790  | 0.993 0.983  |
| ABS_VAR_s104 | 750 | 0.997 0.997 0.987 0.537  | 1.000 0.983  |
| ABS_VAR_s105 | 1250 | 1.000 0.993 0.990 0.867  | 1.000 1.000  |
| ABS_VAR_s106 | 750 | 1.000 0.990 0.963 0.837  | 1.000 1.000  |

## Verdicts (critères figés)
- **G1, généralisation np 6–8 ≥ 0,90 dans ≥ 5/6 graines : non satisfait pour tous les modes.** ABS-BASE 0/6, OFF 2/6, NOPE 3/6, ABS-VAR 0/6.
- **G2, attribution positionnelle : non satisfait au sens strict.**
  - Partie ABS satisfaite : 6/6 graines ≤ 0,70 à L28/32 avec **3 paires seulement** (0,46–0,61).
  - NOPE satisfait : 6/6 ≥ 0,90.
  - OFF ne l'est pas : 4/6 ≥ 0,90 (0,78 et 0,82 pour deux graines non maîtrisées).
- **G3, pas de déficit propre au nombre de paires** : NOPE satisfait (médiane np8 − np5 = −0,046), OFF non (−0,094).

## Interprétation
1. **L'encodage positionnel absolu appris est la cause principale de l'échec de généralisation d'ABS.**
   - ABS échoue à des positions jamais vues, **même avec 3 paires**, et dès qu'on décale le départ sans changer la longueur (o16 : 0,29–0,37).
   - ABS-VAR, entraîné à des positions jusqu'à environ 40, généralise à np 6–7 (0,95–1,00), mais moins à np 8 (0,54–0,88).
   - Sans plongement absolu (NOPE), le test de longueur seule passe dans 6/6 graines.
2. **Les critères échouent surtout faute de maîtrise dans le budget.** OFF et NOPE apprennent plus lentement : 2 à 3 graines sur 6 ne maîtrisent pas np 3–5 en 1 500 mises à jour.
   - *Analyse conditionnelle post hoc, non préenregistrée* : parmi les graines qui maîtrisent (OFF 3/6, NOPE 4/6), np6 vaut ≥ 0,95 dans 7/7 et np8 ≥ 0,87 dans 7/7.
   - Quand le circuit est formé sans dépendance aux positions absolues, il généralise à des nombres de paires jamais vus.
3. **La généralisation exige à la fois la formation du circuit et une position non absolue.** Les longueurs variables aident sans suffire : ABS-VAR ne couvre que les positions effectivement vues.
4. **Conséquence pour MLC-S1** :
   - les échecs à np 6–7 de G0–G4 ne doivent **pas** être interprétés comme une absence de règle associative générale : ils reflètent d'abord l'encodage positionnel ;
   - S2–S5 restent fermés ;
   - une réouverture demanderait un critère S1 révisé (positions non absolues, maîtrise et généralisation), à décider explicitement.

## Suite proposée (non lancée)
Même confirmation avec un budget suffisant pour la maîtrise (par exemple 4 000 mises à jour) ou avec un critère « au plus tard la maîtrise + 500 ». Préenregistrement séparé requis.
