# REPORT V21 — ACQ-EXT3 : ordre et maintien lors de l'intégration d'une transformation nouvelle — 2026-12-06 (nuit)
Protocole figé : `PREREGISTRATION_V21_ACQEXT3.md` (`freeze-acqext3.txt`).
- 9 exécutions (mondes 44, 55, 66 × initialisations 1–3), chacune avec 7 conditions.
- Journaux `acqext3/P1/`, analyse `acqext3/analyze.py`, synthèse `acqext3/summary.txt`. Contrôles 9/9.
- Expériences enrichies identiques dans toutes les conditions : 183, vues exactement 262 fois chacune, soit 2 997 mises à jour de 16.
- Le rejeu ajoute 16 anciennes acquisitions par mise à jour ; il est compté à part.
- L'opérateur TREE est adaptable. L'ensemble H (produits absents) est tenu à part.

## Résultats
| cond | c_seul | nouvelle_1c | compositions_2-3c | anciennes | fermeture_min | mixtes_inedites | plusieurs_c_inedites | inedites_resultat_connu | absentes_H | minstage | intégration | H≥0,80 | secs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A0 (n=9) | 1.00–1.00 | 0.61–0.87 | 0.45–0.75 | 0.80–1.00 | 0.28–0.79 | 0.76–0.95 | 0.48–0.85 | 0.61–0.83 | 0.02–0.21 | 0.93–1.00 | 0/9 | 0/9 | 42 |
| MIXr (n=9) | 1.00–1.00 | 0.64–0.83 | 0.47–0.74 | 1.00–1.00 | 0.32–0.79 | 0.81–0.93 | 0.52–0.85 | 0.65–0.81 | 0.03–0.17 | 1.00–1.00 | 0/9 | 0/9 | 74 |
| A1 (n=9) | 1.00–1.00 | 0.00–0.48 | 0.32–0.45 | 0.31–0.99 | 0.22–0.36 | 0.00–0.46 | 0.34–0.59 | 0.25–0.48 | 0.00–0.04 | 0.00–0.60 | 0/9 | 0/9 | 47 |
| SEQr (n=9) | 1.00–1.00 | 0.00–0.39 | 0.37–0.44 | 1.00–1.00 | 0.20–0.38 | 0.00–0.40 | 0.33–0.42 | 0.25–0.44 | 0.00–0.03 | 0.00–0.50 | 0/9 | 0/9 | 83 |
| A2 (n=9) | 1.00–1.00 | 0.67–0.83 | 0.49–0.76 | 0.58–1.00 | 0.29–0.81 | 0.83–0.93 | 0.50–0.87 | 0.62–0.84 | 0.06–0.20 | 1.00–1.00 | 0/9 | 0/9 | 57 |
| A3 (n=9) | 1.00–1.00 | 0.66–0.84 | 0.50–0.76 | 1.00–1.00 | 0.29–0.81 | 0.80–0.95 | 0.57–0.87 | 0.66–0.83 | 0.06–0.25 | 1.00–1.00 | 0/9 | 0/9 | 92 |
| A4 (n=9) | 1.00–1.00 | 0.69–0.95 | 0.62–0.80 | 1.00–1.00 | 0.40–0.83 | 0.84–0.98 | 0.66–0.89 | 0.75–0.86 | 0.15–0.46 | 1.00–1.00 | 0/9 | 0/9 | 323 |

AE1 (A2 − A1) : compositions ≥ +0,10 ET min par étape ≥ +0,20, dans ≥ 7/9
 A2−A1 [comp] moyenne +0.513, positifs 9/9, valeurs [0.66, 0.357, 0.668, 0.652, 0.352, 0.349, 0.675, 0.308, 0.596]
 A2−A1 [minstage] moyenne +0.731, positifs 9/9, valeurs [1.0, 0.5, 0.9, 1.0, 0.6, 0.45, 1.0, 0.4, 0.725]
 → AE1 9/9 → satisfait
AE2 (A2 − A0) : compositions ≥ −0,03 en moyenne
 A2−A0 [comp] moyenne +0.014, positifs 6/9, valeurs [0.013, 0.0, -0.005, 0.06, 0.005, 0.02, 0.03, -0.012, 0.012]
 → AE2 satisfait
AE3 (A3 − A2) : anciennes ≥ +0,05 en moyenne OU A3 anciennes ≥ 0,95 dans ≥ 7/9 ; ET compositions ≥ −0,03
 A3−A2 [anciennes] moyenne +0.104, positifs 4/9, valeurs [0.0, 0.423, 0.003, 0.0, 0.257, 0.0, 0.0, 0.257, 0.0]
 A3−A2 [comp] moyenne +0.010, positifs 5/9, valeurs [0.0, 0.044, 0.013, -0.02, 0.028, -0.015, -0.002, 0.038, 0.006]
 A3 anciennes ≥ 0,95 : 9/9 → AE3 satisfait
Descriptif : maintien (rejeu) et ordre
 SEQr−A1 [anciennes] moyenne +0.303, positifs 9/9, valeurs [0.277, 0.653, 0.007, 0.137, 0.68, 0.02, 0.23, 0.69, 0.03]
 SEQr−A1 [comp] moyenne -0.029, positifs 5/9, valeurs [0.013, 0.035, -0.015, 0.004, 0.053, -0.266, 0.013, -0.009, -0.089]
 SEQr−A1 [minstage] moyenne -0.089, positifs 1/9, valeurs [0.0, -0.025, -0.1, 0.0, 0.05, -0.425, 0.0, -0.1, -0.2]
 MIXr−A0 [anciennes] moyenne +0.046, positifs 4/9, valeurs [0.0, 0.197, 0.0, 0.027, 0.01, 0.0, 0.0, 0.183, 0.0]
 MIXr−A0 [comp] moyenne +0.011, positifs 7/9, valeurs [-0.012, 0.006, -0.015, 0.04, 0.034, 0.006, 0.025, 0.002, 0.012]
 MIXr−A0 [minstage] moyenne +0.010, positifs 2/9, valeurs [0.0, 0.0, 0.0, 0.067, 0.0, 0.025, 0.0, 0.0, 0.0]
 A3−A0 [anciennes] moyenne +0.046, positifs 4/9, valeurs [0.0, 0.197, 0.0, 0.027, 0.01, 0.0, 0.0, 0.183, 0.0]
 A3−A0 [comp] moyenne +0.024, positifs 9/9, valeurs [0.013, 0.044, 0.008, 0.04, 0.033, 0.005, 0.028, 0.026, 0.018]
 A3−A0 [minstage] moyenne +0.010, positifs 2/9, valeurs [0.0, 0.0, 0.0, 0.067, 0.0, 0.025, 0.0, 0.0, 0.0]
 A3−MIXr [anciennes] moyenne +0.000, positifs 0/9, valeurs [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
 A3−MIXr [comp] moyenne +0.013, positifs 6/9, valeurs [0.025, 0.038, 0.023, -0.0, -0.0, -0.002, 0.004, 0.024, 0.006]
 A3−MIXr [minstage] moyenne +0.000, positifs 0/9, valeurs [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

Trajectoires (moyennes sur 9) aux fins d'étape 1–4 : compositions mixtes | anciennes | exactitude par étape
  A0 fin étape 1: mixtes 0.189 anciennes 0.238 par_etape 0.64/0.44/0.40/0.34/0.21
  A0 fin étape 2: mixtes 0.627 anciennes 0.676 par_etape 1.00/0.97/0.91/0.92/0.78
  A0 fin étape 3: mixtes 0.827 anciennes 0.849 par_etape 1.00/1.00/1.00/1.00/0.98
  A0 fin étape 4: mixtes 0.875 anciennes 0.921 par_etape 1.00/1.00/1.00/1.00/1.00
  A1 fin étape 1: mixtes 0.104 anciennes 0.736 par_etape 1.00/0.01/0.20/0.03/0.03
  A1 fin étape 2: mixtes 0.281 anciennes 0.016 par_etape 0.80/1.00/0.47/0.00/0.13
  A1 fin étape 3: mixtes 0.781 anciennes 0.053 par_etape 1.00/0.93/1.00/0.00/0.19
  A1 fin étape 4: mixtes 0.046 anciennes 0.719 par_etape 0.13/0.13/0.04/1.00/0.49
  A2 fin étape 1: mixtes 0.008 anciennes 0.606 par_etape 0.07/0.00/0.01/0.02/0.00
  A2 fin étape 2: mixtes 0.240 anciennes 0.154 par_etape 1.00/0.97/0.44/0.00/0.03
  A2 fin étape 3: mixtes 0.767 anciennes 0.130 par_etape 1.00/1.00/1.00/0.00/0.16
  A2 fin étape 4: mixtes 0.858 anciennes 0.247 par_etape 1.00/1.00/1.00/1.00/0.53
  A3 fin étape 1: mixtes 0.008 anciennes 0.666 par_etape 0.06/0.00/0.01/0.02/0.00
  A3 fin étape 2: mixtes 0.319 anciennes 0.987 par_etape 0.99/0.94/0.51/0.00/0.00
  A3 fin étape 3: mixtes 0.758 anciennes 1.000 par_etape 1.00/1.00/0.99/0.00/0.01
  A3 fin étape 4: mixtes 0.844 anciennes 1.000 par_etape 1.00/1.00/1.00/1.00/0.70

Inédites à résultat connu vs absentes H (moyennes) : {'A0': (0.743, 0.093), 'MIXr': (0.745, 0.079), 'A1': (0.34, 0.011), 'SEQr': (0.35, 0.01), 'A2': (0.758, 0.132), 'A3': (0.768, 0.146), 'A4': (0.822, 0.302)}

Note de lecture des trajectoires : les « fins d'étape » de CUM (A2, A3) tombent après 31, 180, 581, 1 534 et 2 997 mises à jour, celles de SEQ et MIX après 246, 770, 1 425, 2 211 et 2 997. Les trajectoires se comparent donc par étape de contenu, pas par budget.

## Verdicts (critères figés)
- **AE1, le cumulatif bat le séquentiel strict : satisfait (9/9).**
  - Compositions : A2 − A1 = +0,51.
  - Minimum par étape : +0,73.
  - Le séquentiel strict oublie les étapes précédentes : le minimum par étape tombe à 0,00–0,60.
- **AE2, le cumulatif n'est pas inférieur au mélange : satisfait.** A2 − A0 = +0,014 (6/9 positifs). Il n'est pas non plus supérieur.
- **AE3, le rejeu maintient les anciennes acquisitions sans coût sur les compositions : satisfait.** A3 conserve les anciennes acquisitions à 1,00 dans 9/9, contre 0,58–1,00 pour A2 ; compositions +0,010.
- **AE4, intégration complète : 0/9 dans toutes les conditions, y compris le réentraînement conjoint A4.** Les compositions 2–3c plafonnent à 0,80, et la fermeture minimale à 0,83.
- **AE5, transformations absentes (H) : 0/9 partout.** H vaut 0,01–0,15 en moyenne selon la condition, 0,30 pour A4. Ce résultat est rapporté **séparément** des séquences inédites à résultat déjà connu (0,74–0,82 ; A1/SEQr 0,34).

## Interprétation
1. **L'ordre seul ne fait que distinguer le séquentiel strict, qui échoue, des autres.**
   - À expériences identiques, le cumulatif atteint le niveau du mélange, sans le dépasser.
   - Le séquentiel strict oublie à l'intérieur même des nouvelles expériences : 0,00 sur l'étape 4 à la fin de l'étape 3. Le rejeu des anciennes acquisitions (SEQr) ne corrige pas cet oubli, puisqu'il ne rejoue pas les étapes nouvelles.
2. **Le maintien est un mécanisme distinct de l'ordre.**
   - Sans rejeu, les anciennes acquisitions chutent en cours d'acquisition, même en cumulatif : 0,13–0,25 aux étapes 2–4 en A2.
   - Le rejeu les garde à 1,00 sans freiner l'acquisition (A3).
   - Ordre et maintien sont **séparables** : A3 − MIXr = 0 sur les anciennes acquisitions, +0,013 sur les compositions.
3. **Le plafond d'intégration ne vient ni de l'ordre ni du maintien.**
   - Même le réentraînement conjoint, avec 6 fois plus de calcul, n'intègre pas (0/9) et ne généralise pas à H (≤ 0,46).
   - Ce plafond est cohérent avec le diagnostic d'ACQ-EXT2 : l'opérateur et la quantité de contenu d'acquisition limitent, pas l'organisation.
4. **Séquences inédites à résultat connu et transformations absentes : deux mesures à ne pas confondre.**
   - Les combinaisons inédites qui produisent un résultat déjà observé sont bien prédites (0,74–0,82).
   - Les produits jamais observés (H) ne le sont pas : il y a recombinaison vers des résultats connus, mais pas d'extrapolation à des transformations nouvelles.

## Limites
- Opérateur unique, 3 mondes, budget égal à celui d'ACQ-EXT2.
- Les seuils d'intégration (AE4) sont exigeants et repris d'ACQ-EXT/ACQ-EXT2.
- La partition H est tenue à part par construction : le générateur l'exclut de toutes les expériences.
