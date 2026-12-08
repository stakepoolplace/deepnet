# REPORT V21 — ACQ-EXT2 : contenu des expériences vs curriculum — 2026-12-06
Protocole figé : `PREREGISTRATION_V21_ACQEXT2.md` (`freeze-acqext2.txt`).
- 9 exécutions (initialisations 1–3 × mondes 11, 22, 33), journaux `acqext2/P1/`, analyse `acqext2/analyze.py`, synthèse `acqext2/summary.txt`.
- Contrôles 20/20 ; vérification `acqext2/verification.txt`.
- Phase initiale : anciennes 1,00 dans 9/9 ; tampon sans violation de H (0).
- A5 symbolique : c induit exactement depuis l'étape 1 seule (15 mots, 360 vérifications), toutes évaluations 1,00, H compris.

## Résultats (min–max sur 9)
| cond | nouvelle_1c | compositions_2-3c | anciennes | u×c3 | c3×u | c3×c3 | aleatoire | gauche | H | Hg | c_seul | étapes (min) | intégration | H≥0,80 | params | secs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A0 | 0.59–0.71 | 0.00–0.02 | 1.00–1.00 | 0.00–0.00 | 0.00–0.00 | 0.00–0.00 | 0.14–0.18 | 0.19–0.23 | 0.01–0.12 | 0.00–0.15 | 1.00–1.00 | 1.00/1.00/0.72/0.00/0.00 | 0/9 | 0/9 | 26000 | 61 |
| A1 | 0.72–0.86 | 0.55–0.77 | 0.80–1.00 | 0.77–0.94 | 0.75–1.00 | 0.47–0.83 | 0.60–0.69 | 0.60–0.76 | 0.03–0.20 | 0.00–0.24 | 1.00–1.00 | 1.00/1.00/1.00/0.98/1.00 | 0/9 | 0/9 | 26000 | 43 |
| A1r | 0.72–0.85 | 0.59–0.79 | 1.00–1.00 | 0.76–0.94 | 0.86–0.96 | 0.42–0.80 | 0.57–0.69 | 0.62–0.77 | 0.02–0.20 | 0.00–0.22 | 1.00–1.00 | 1.00/1.00/1.00/1.00/1.00 | 0/9 | 0/9 | 26000 | 72 |
| A2 | 0.04–0.43 | 0.29–0.51 | 0.31–0.98 | 0.48–0.79 | 0.48–0.76 | 0.24–0.50 | 0.21–0.34 | 0.19–0.56 | 0.00–0.02 | 0.00–0.08 | 1.00–1.00 | 0.33/0.19/0.03/0.19/1.00 | 0/9 | 0/9 | 26000 | 45 |
| A3 | 0.02–0.43 | 0.36–0.56 | 1.00–1.00 | 0.48–0.71 | 0.48–0.80 | 0.24–0.53 | 0.20–0.40 | 0.26–0.67 | 0.00–0.03 | 0.00–0.05 | 1.00–1.00 | 0.20/0.12/0.03/0.17/1.00 | 0/9 | 0/9 | 26000 | 66 |
| A4 | 0.76–0.91 | 0.60–0.81 | 0.99–1.00 | 0.89–0.96 | 0.82–1.00 | 0.52–0.83 | 0.59–0.77 | 0.63–0.79 | 0.15–0.38 | 0.04–0.33 | 1.00–1.00 | 1.00/1.00/1.00/1.00/0.96 | 0/9 | 0/9 | 26000 | 287 |
| I_E | 0.00–0.00 | 0.03–0.18 | 1.00–1.00 | 0.00–0.20 | 0.00–0.17 | 0.01–0.09 | 0.02–0.12 | 0.02–0.13 | 0.00–0.01 | 0.00–0.02 | 0.00–0.00 | 0.00/0.00/0.00/0.00/0.02 | 0/9 | 0/9 | 64 | 69 |
| I_EH | 0.09–0.20 | 0.05–0.28 | 0.99–1.00 | 0.10–0.38 | 0.10–0.36 | 0.03–0.19 | 0.05–0.24 | 0.08–0.23 | 0.00–0.01 | 0.00–0.00 | 1.00–1.00 | 0.33/0.06/0.10/0.31/0.10 | 0/9 | 0/9 | 1104 | 72 |
| I_EC1 | 0.66–0.75 | 0.32–0.73 | 1.00–1.00 | 0.48–0.91 | 0.59–0.92 | 0.27–0.74 | 0.30–0.58 | 0.41–0.68 | 0.02–0.08 | 0.00–0.10 | 1.00–1.00 | 1.00/1.00/0.97/0.96/0.85 | 0/9 | 0/9 | 16576 | 76 |
| I_EC2 | 0.35–0.54 | 0.11–0.51 | 0.97–1.00 | 0.40–0.82 | 0.28–0.79 | 0.11–0.54 | 0.16–0.36 | 0.19–0.40 | 0.00–0.02 | 0.00–0.01 | 0.00–1.00 | 0.80/0.78/0.60/0.75/0.46 | 0/9 | 0/9 | 8320 | 78 |
| I_EC | 0.75–0.89 | 0.62–0.78 | 1.00–1.00 | 0.72–0.91 | 0.72–0.94 | 0.48–0.80 | 0.65–0.71 | 0.64–0.79 | 0.08–0.39 | 0.00–0.45 | 1.00–1.00 | 1.00/1.00/1.00/1.00/0.98 | 0/9 | 0/9 | 24832 | 78 |
| I_Eexh | 0.00–0.02 | 0.02–0.18 | 1.00–1.00 | 0.00–0.12 | 0.00–0.13 | 0.00–0.08 | 0.02–0.11 | 0.02–0.11 | 0.00–0.01 | 0.00–0.02 | 0.00–1.00 | 0.00/0.00/0.00/0.00/0.00 | 0/9 | 0/9 | 0 | 144 |

A1r−A0 (compositions_2-3c) : moyenne +0.689, positifs 9/9, min +0.590, max +0.770 → seuil 0.2: satisfait
A3−A1r (compositions_2-3c) : moyenne -0.223, positifs 0/9, min -0.280, max -0.137 → seuil 0.1: non satisfait
A2−A1 (compositions_2-3c) : moyenne -0.238, positifs 0/9, min -0.340, max -0.157 → seuil 0.1: non satisfait
A1r−A1 (anciennes) : moyenne +0.065, positifs 8/9, min +0.000, max +0.203 → seuil 0.0: satisfait
A3−A1r (H) : moyenne -0.067, positifs 0/9, min -0.167, max -0.020 → seuil 0.1: non satisfait
A2−A1 (nouvelle_1c) : moyenne -0.532, positifs 0/9, min -0.710, max -0.364 → seuil 0.1: non satisfait
gel I_E : A1r − I_E compositions moyenne +0.602, ≥0,20 dans 9/9 ; à ≤0,05 de A1r avec anciennes ≥0,95 : 0/9
gel I_EH : A1r − I_EH compositions moyenne +0.536, ≥0,20 dans 9/9 ; à ≤0,05 de A1r avec anciennes ≥0,95 : 0/9
gel I_EC1 : A1r − I_EC1 compositions moyenne +0.157, ≥0,20 dans 3/9 ; à ≤0,05 de A1r avec anciennes ≥0,95 : 1/9
gel I_EC2 : A1r − I_EC2 compositions moyenne +0.394, ≥0,20 dans 9/9 ; à ≤0,05 de A1r avec anciennes ≥0,95 : 0/9
gel I_EC : A1r − I_EC compositions moyenne -0.014, ≥0,20 dans 0/9 ; à ≤0,05 de A1r avec anciennes ≥0,95 : 9/9

« étapes » : exactitude finale sur les expériences d'acquisition elles-mêmes, par étape 1–5 (minimum). « c_seul » : feuille c décodée sans composition.

## Verdicts (critères figés)
- **Intégration réussie : 0/9 dans toutes les conditions**, y compris le réentraînement complet A4. **Inédites H ≥ 0,80 : 0/9 partout** (max 0,38, A4).
- **Effet du contenu** (A1r − A0, compositions) : **+0,689**, 9/9 positifs. **Satisfait.**
  - Avec les seules observations à un c, les compositions restent ≈ 0.
  - Avec les données enrichies (c avec lui-même, plusieurs c), elles atteignent 0,59–0,79, sans perte des anciennes (1,00 avec rejeu).
- **Effet du curriculum à contenu identique** :
  - avec rejeu : A3 − A1r = **−0,223**, 0/9 positifs ;
  - sans rejeu : A2 − A1 = **−0,238**, 0/9.
  - **Le curriculum préenregistré (fenêtres exclusives) nuit.**
  - Cause visible dans l'apprentissage par étape : les étapes précoces sont **oubliées** en fin d'acquisition (étape 1 : 0,20–0,33 pour A3, contre 1,00 en ordre mélangé ; c seul : 0,02–0,43).
  - Le rejeu des anciennes protège les anciennes transformations (A3 : 1,00), mais pas les premières expériences sur c.
- **Effet du rejeu** (A1r − A1, anciennes) : +0,065, 8/9. A1 perd jusqu'à 0,20 sur les anciennes.
- **§7 — composants**, gels par rapport à A1r :
  - **Opérateur nécessaire.** Plongement de c seul (I_E) ou avec lecture (I_EH) : −0,60 et −0,54, 9/9.
  - **Lecture non nécessaire.** Avec opérateur adaptable et lecture figée (I_EC), on obtient −0,014 ; résultat à ≤ 0,05 de A1r dans 9/9, anciennes 1,00.
  - **Adaptation partielle.**
    - 1re couche seule (I_EC1) : −0,157 en moyenne ; ≥ 0,20 dans 3/9 ; à ≤ 0,05 de A1r dans 1/9. Partiel, critère « suffit » non atteint.
    - 2e couche seule (I_EC2) : −0,394.
  - **Espace figé** : avec opérateur et lecture figés, le plongement de c optimisé sous supervision exhaustive (meilleur de 5 redémarrages, I_Eexh) donne nouvelles ≤ 0,02 et compositions ≤ 0,18.

## Interprétation
1. **Le contenu des expériences est déterminant.** Pour que la nouvelle transformation se compose, il faut des expériences où elle se compose avec elle-même et avec plusieurs autres. C'est confirmé ici, préenregistré et à contenu contrôlé ; cela confirme le diagnostic post hoc d'ACQ-EXT.
2. **L'ordre n'apporte rien sous la forme testée.** Un curriculum à fenêtres exclusives provoque un oubli interne à l'acquisition. Un curriculum **cumulatif** (les étapes antérieures restent échantillonnées) n'a **pas** été testé : c'est une variante distincte, à préenregistrer.
3. **Intégrer exige de modifier l'opérateur, pas la lecture.** L'opérateur figé est une **limitation d'optimisation/représentation de cet opérateur**, pas une impossibilité mathématique : avec la même lecture figée, l'opérateur adapté atteint le niveau de A1r. Les échecs d'optimisation dans l'espace figé (I_E, I_Eexh) ne prouvent pas l'absence de toute représentation. La 1re couche porte la plus grande part de l'adaptation nécessaire.
4. **La généralisation compositionnelle reste incomplète.**
   - Toutes les expériences d'acquisition sont apprises (≈ 1,00), mais les compositions nouvelles plafonnent à 0,59–0,81, y compris en réentraînement complet.
   - Les transformations **jamais rencontrées**, même comme intermédiaires, ne sont presque pas atteintes (H ≤ 0,38).
   - Le réseau intègre c dans les combinaisons proches de celles vues, mais n'étend pas l'ensemble de ses transformations aux éléments inédits du groupe.
   - **Extension des capacités accessibles : partielle. Extension conceptuelle ouverte : non démontrée.**
5. **Coût** :
   - A1r : 3 000 mises à jour, 48 000 nouvelles + 48 000 anciennes, 26 000 paramètres, ≈ 72 s ;
   - I_EC : 24 832 paramètres, même coût ;
   - A4 : 11 000 × 32 exemples, ≈ 287 s ;
   - symbolique : 360 vérifications, 1 entier.

## Suites (non lancées)
- Curriculum cumulatif à contenu identique.
- Un volume d'expériences enrichies plus grand, à contenu contrôlé, pour séparer la quantité de la structure.
- Diagnostic de la généralisation vers H : profondeur et parenthésages, de façon analogue à SEG-05 phase 0.
