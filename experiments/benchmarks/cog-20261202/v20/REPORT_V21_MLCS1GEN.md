# REPORT V21 — MLC-S1 GEN : objectifs intermédiaires génériques et réplication du plateau budgétaire — 2026-12-06
Protocole figé : `PREREGISTRATION_V21_MLCS1GEN.md` (`freeze-mlcs1gen.txt`).
- 14 exécutions sur le PC distant : G0–G3 × graines 1–3, 6 000 mises à jour, plus TF diagnostic des graines 2 et 3.
- Journaux `mlcs/gen/run/`, analyse `mlcs/gen/analyze.py`, synthèse `mlcs/gen/summary.txt`.
- Contrôles techniques 9/9.

## Partie 1 — réplication du plateau budgétaire (descriptif)
| Exécution | Sortie du plateau | État à 6 000 mises à jour (np3 / np4 / np5) |
|---|---|---|
| TF diag graine 1 (antérieure) | entre 3 000 et 4 500 | 0,87 / 0,82 / 0,73 |
| TF diag graine 2 | dès 3 000 (np2 0,95) | 1,00 / 0,94 / 0,80 |
| TF diag graine 3 | entre 3 000 et 4 500 | 1,00 / 1,00 / 1,00 |
| G0 graine 1 | — | maîtrise stable à 4 500 |
| G0 graine 2 | — | 0,96 en fin d'entraînement, sans maîtrise stable aux évaluations périodiques |
| G0 graine 3 | — | première maîtrise à 6 000 |

**Le plateau n'est pas définitif. Il est répliqué sur 5 initialisations** : toutes quittent le plateau avant 6 000 mises à jour, et 3 ou 4 atteignent la maîtrise. La position de la transition varie fortement d'une graine à l'autre, entre ≈ 3 000 et ≥ 6 000.

## Partie 2 — objectifs auxiliaires
| bras | maîtrise stable (maj.) s1/s2/s3 | 1re maîtrise | np3–5 final | np6 | np7 | clé/liaison/autre/perm. (min) | sonde clé ANS couches 0–4 (moy) | sonde valeur ANS couches 0–4 (moy) | cibles aux. | params | secs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| G0 | 4500 / -1 / -1 | 4500 / -1 / 6000 | 1.00 / 0.96 / 0.98 | 0.31 / 0.66 / 0.49 | 0.29 / 0.35 / 0.40 | 0.97 / 0.97 / 0.98 / 0.95 | 0.14 0.44 0.47 0.66 0.59 | 0.19 0.43 0.65 0.88 0.98 | 0.00e+00 | 208440 | 2146 |
| G1 | 500 / 500 / 500 | 500 / 500 / 500 | 1.00 / 1.00 / 1.00 | 0.33 / 0.69 / 0.23 | 0.29 / 0.39 / 0.37 | 1.00 / 1.00 / 1.00 / 1.00 | 0.14 1.00 1.00 1.00 1.00 | 0.19 0.45 0.88 1.00 1.00 | 8.64e+05 | 208440 | 2164 |
| G2 | 2000 / 2750 / 5500 | 2000 / 2750 / 5500 | 1.00 / 1.00 / 1.00 | 0.31 / 0.36 / 0.35 | 0.31 / 0.36 / 0.32 | 1.00 / 1.00 / 1.00 / 1.00 | 0.14 1.00 1.00 0.99 0.98 | 0.19 0.47 0.83 0.95 1.00 | 3.13e+07 | 250300 | 2262 |
| G3 | 3250 / 4500 / -1 | 3250 / 4500 / -1 | 1.00 / 1.00 / 0.89 | 0.33 / 0.41 / 0.36 | 0.33 / 0.33 / 0.35 | 0.88 / 0.94 / 0.92 / 0.92 | 0.14 1.00 1.00 1.00 0.99 | 0.19 0.47 0.80 0.92 0.98 | 2.71e+06 | 250300 | 1991 |
G2 vs G0 : maîtrise stable 3/3=True, rapports maj. (censuré 6000) = [0.44, 0.46, 0.92] -> non satisfait
G3 vs G0 : maîtrise stable 3/3=False, rapports maj. (censuré 6000) = [0.72, 0.75, 1.0] -> non satisfait
G0 s1 temps jusqu’à maîtrise stable (s) = 1655
G1 s1 temps jusqu’à maîtrise stable (s) = 191
G2 s1 temps jusqu’à maîtrise stable (s) = 817
G3 s1 temps jusqu’à maîtrise stable (s) = 1070
G0 s2 temps jusqu’à maîtrise stable (s) = 2136
G1 s2 temps jusqu’à maîtrise stable (s) = 190
G2 s2 temps jusqu’à maîtrise stable (s) = 1107
G3 s2 temps jusqu’à maîtrise stable (s) = 1460
G0 s3 temps jusqu’à maîtrise stable (s) = 2144
G1 s3 temps jusqu’à maîtrise stable (s) = 191
G2 s3 temps jusqu’à maîtrise stable (s) = 1946
G3 s3 temps jusqu’à maîtrise stable (s) = 1991

## Verdicts (critères figés)
- **C1 (G2, tous les décalages, vs G0)** : maîtrise stable 3/3. Rapports de mises à jour 0,44 / 0,46 / 0,92 (seuil ≤ 0,5 dans chaque graine). **Non satisfait**, à cause de la graine 3 (5 500 contre 6 000 censuré).
  - Accélération nette dans 2/3 graines : 2 000 et 2 750 contre 4 500 et > 6 000.
  - En temps de calcul jusqu'à la maîtrise : 817 / 1 107 / 1 946 s contre 1 655 / > 2 136 / > 2 144 s pour G0.
- **C2 (G3, 2 décalages aléatoires par mise à jour, vs G0)** : maîtrise 2/3, rapports 0,72 / 0,75 / 1,0. **Non satisfait.**
- **Circuit** :
  - G2 : interventions 1,00 ;
  - G1 : 1,00 ;
  - G0 : ≥ 0,95 ;
  - G3 : minimum 0,88, sa graine 3 n'ayant pas maîtrisé S1.
- **Hors distribution (np 6–7)** : aucun bras ne généralise (≤ 0,69). Les accélérations ne sont pas des preuves de généralisation.

## Observations (descriptives)
1. **Choix manuel contre générique.** G1 (deux décalages choisis par le concepteur) maîtrise en 500 mises à jour dans les 3 graines, soit 4 à 11 fois plus vite que G2. Il utilise 36 fois moins de cibles auxiliaires (8,6·10⁵ contre 3,1·10⁷).
   - L'objectif générique **contient** les étapes utiles, mais elles y sont diluées parmi 23 décalages.
   - L'information structurelle du concepteur vaut donc un facteur important. Le système n'a **pas** découvert seul quelles étapes privilégier.
   - La pondération apprise (G4) est précisément la question suivante. Les conditions préenregistrées pour la lancer sont remplies : G2 et G3 échouent partiellement.
2. **Identification de la clé** :
   - dans tous les bras auxiliaires, le mot interrogé est décodable linéairement à ANS dès la couche 1 (1,00) ;
   - pour G0, il ne l'est que partiellement (0,44–0,66), alors que la valeur l'est en sortie (0,98).
   G0 forme donc un circuit dont la représentation intermédiaire diffère, sans représentation linéaire explicite de la clé à ANS. Les interventions confirment néanmoins un comportement de récupération correct (≥ 0,95).
3. **Récupération de la valeur** : tous les bras qui maîtrisent atteignent 0,98–1,00 en sortie. La sonde « valeur » vaut ≈ 0,45 à la couche 1, ce qui est la référence de mélange du contexte.

## Conclusion
- Des objectifs intermédiaires **génériques**, sans choix de position, accélèrent la formation du circuit dans 2/3 graines. Ils produisent un circuit vérifié par interventions, mais **ne satisfont pas le critère préenregistré** : une graine reste lente, et un sous-ensemble aléatoire de 2 décalages est plus faible.
- Le choix manuel des décalages reste très supérieur. La découverte autonome des étapes pertinentes n'est **pas démontrée**.
- Le plateau de la référence est budgétaire et répliqué.
- S2–S5 restent fermés : la maîtrise de S1 n'est obtenue sans prior qu'avec un budget suffisant et de façon variable selon la graine.
- **Suite proposée** (non lancée, préenregistrement requis) : G4, pondération apprise des décalages (par exemple un coefficient par décalage, optimisé sur la réduction de la perte principale en validation). Le coût de G2 (36 fois plus de cibles) est à intégrer à la comparaison.
