# REPORT V21 — TREE-DEPTH : généralisation en profondeur de la composition récursive — 2026-12-06 (nuit)
Protocole figé : `PREREGISTRATION_V21_TREEDEPTH.md` (`freeze-treedepth.txt`).
- 96 exécutions, lexiques 31, 37, 41 × graines 1–2.
- Journaux `treedepth/P1/`, analyse `treedepth/analyze.py`, synthèse `treedepth/summary.txt`. Contrôles 15/15.
- Constituants fournis.

## Résultats
## Partie 1 — distributions (min–max sur 6)
| cond | vu | profond inédit | long peu profond | K8d7 | K16 d4 | K16 d15 | K12 équil. | K12 peigne g. | K12 peigne d. | cohérence K12 |
|---|---|---|---|---|---|---|---|---|---|---|
| R4 (n=6) | 1.00–1.00 | 0.90–0.98 | 0.63–0.87 | 0.98–0.99 | 0.48–0.78 | 0.87–0.98 | 0.78–0.94 | 0.92–1.00 | 0.94–0.99 | 0.34–0.74 |
| R6 (n=6) | 1.00–1.00 | 0.99–1.00 | 0.98–1.00 | 1.00–1.00 | 0.95–0.99 | 0.99–1.00 | 0.99–1.00 | 0.99–1.00 | 0.99–1.00 | 0.95–0.99 |
| S8 (n=6) | 0.83–1.00 | 0.39–1.00 | 0.36–1.00 | 0.51–1.00 | 0.37–1.00 | 0.28–1.00 | 0.39–1.00 | 0.31–1.00 | 0.35–1.00 | 0.00–1.00 |
| B6 (n=6) | 1.00–1.00 | 0.93–0.98 | 0.89–0.95 | 0.96–0.99 | 0.87–0.95 | 0.82–0.95 | 0.98–1.00 | 1.00–1.00 | 0.64–0.84 | 0.65–0.83 |
| C6 (n=6) | 0.68–0.75 | 0.28–0.34 | 0.17–0.20 | 0.41–0.50 | 0.15–0.21 | 0.17–0.25 | 0.26–0.37 | 1.00–1.00 | 0.16–0.19 | 0.00–0.00 |
| U6 (n=6) | 1.00–1.00 | 1.00–1.00 | 0.98–1.00 | 1.00–1.00 | 0.97–0.99 | 0.99–1.00 | 0.99–1.00 | 1.00–1.00 | 0.99–1.00 | 0.95–1.00 |

Tableau croisé charge × profondeur, R4 (moyenne pondérée sur 6 ; colonnes d≤5 | 6–8 | ≥9) :
  b1: NA | NA | 0.943(n=924)
  b2: NA | 0.864(n=264) | 0.917(n=1638)
  b3-4: 0.847(n=1278) | 0.845(n=4284) | 0.853(n=1662)
  b>=5: 0.803(n=2418) | 0.790(n=4890) | 0.852(n=642)

TD1 (R4, par exécution) :
  ('w31', 's1'): b3-4 (d≥9 − d≤5) = -0.030 ; acc(b≥5) − acc(b2) = -0.099 → non
  ('w31', 's2'): b3-4 (d≥9 − d≤5) = -0.006 ; acc(b≥5) − acc(b2) = -0.085 → non
  ('w37', 's1'): b3-4 (d≥9 − d≤5) = +0.028 ; acc(b≥5) − acc(b2) = -0.107 → oui
  ('w37', 's2'): b3-4 (d≥9 − d≤5) = +0.038 ; acc(b≥5) − acc(b2) = -0.153 → oui
  ('w41', 's1'): b3-4 (d≥9 − d≤5) = -0.030 ; acc(b≥5) − acc(b2) = -0.137 → oui
  ('w41', 's2'): b3-4 (d≥9 − d≤5) = +0.038 ; acc(b≥5) − acc(b2) = -0.081 → non
 → TD1 3/6 → non satisfait
TD2 (R6 − C6 ≥ +0,20 sur long peu profond ET profond inédit, ≥ 5/6)
  R6−C6 [longsh] : moyenne +0.801, ≥0.2: 6/6, valeurs [0.808, 0.803, 0.795, 0.797, 0.782, 0.823]
  R6−C6 [deep] : moyenne +0.686, ≥0.2: 6/6, valeurs [0.701, 0.695, 0.688, 0.661, 0.714, 0.657]
 → TD2 satisfait
TD3 (S8 − R4 ≥ +0,10 sur long peu profond, ≥ 5/6)
  S8−R4 [longsh] : moyenne +0.087, ≥0.1: 5/6, valeurs [-0.367, 0.131, 0.223, 0.27, 0.101, 0.164]
 → TD3 satisfait

## Partie 2 — organisation (min–max sur 6)
| régime (1000) | vu | profond inédit | long peu profond | K8d7 |
|---|---|---|---|---|
| MIX (n=6) | 0.17–0.51 | 0.17–0.34 | 0.16–0.31 | 0.16–0.34 |
| SEQk (n=6) | 1.00–1.00 | 0.99–1.00 | 0.96–0.99 | 1.00–1.00 |
| CUMk (n=6) | 0.19–0.67 | 0.15–0.37 | 0.16–0.36 | 0.15–0.41 |
| SEQd (n=6) | 1.00–1.00 | 1.00–1.00 | 0.98–0.99 | 1.00–1.00 |
| CUMd (n=6) | 0.17–0.94 | 0.15–0.65 | 0.16–0.50 | 0.14–0.79 |
| régime (1500) | vu | profond inédit | long peu profond | K8d7 |
|---|---|---|---|---|
| MIX (n=6) | 0.96–1.00 | 0.63–1.00 | 0.36–0.99 | 0.84–1.00 |
| SEQk (n=6) | 1.00–1.00 | 1.00–1.00 | 0.99–1.00 | 1.00–1.00 |
| CUMk (n=6) | 1.00–1.00 | 1.00–1.00 | 0.98–0.99 | 1.00–1.00 |
| SEQd (n=6) | 1.00–1.00 | 1.00–1.00 | 1.00–1.00 | 1.00–1.00 |
| CUMd (n=6) | 1.00–1.00 | 1.00–1.00 | 0.98–0.99 | 1.00–1.00 |
TD4 (1 000 : x − MIX ≥ +0,30 sur vu, ≥ 5/6)
  SEQk−MIX [vu] : moyenne +0.696, ≥0.3: 6/6, valeurs [0.792, 0.49, 0.826, 0.609, 0.824, 0.633]
  → SEQk : satisfait
  CUMk−MIX [vu] : moyenne +0.087, ≥0.3: 0/6, valeurs [0.143, 0.16, 0.035, 0.147, 0.012, 0.022]
  → CUMk : non satisfait
  SEQd−MIX [vu] : moyenne +0.696, ≥0.3: 6/6, valeurs [0.792, 0.49, 0.826, 0.609, 0.824, 0.633]
  → SEQd : satisfait
  CUMd−MIX [vu] : moyenne +0.107, ≥0.3: 1/6, valeurs [0.083, 0.433, 0.017, 0.127, -0.004, -0.011]
  → CUMd : non satisfait
TD5 (1 500 : x − MIX ≥ +0,05 sur long peu profond ET profond inédit, ≥ 5/6)
  SEQk−MIX [longsh] : moyenne +0.143, ≥0.05: 2/6, valeurs [0.032, 0.011, 0.144, 0.019, 0.634, 0.017]
  SEQk−MIX [deep] : moyenne +0.070, ≥0.05: 1/6, valeurs [0.004, 0.006, 0.034, 0.001, 0.371, 0.002]
  → SEQk : non satisfait
  CUMk−MIX [longsh] : moyenne +0.135, ≥0.05: 2/6, valeurs [0.016, 0.005, 0.135, 0.012, 0.628, 0.015]
  CUMk−MIX [deep] : moyenne +0.069, ≥0.05: 1/6, valeurs [0.004, 0.005, 0.033, 0.0, 0.371, 0.001]
  → CUMk : non satisfait
  SEQd−MIX [longsh] : moyenne +0.144, ≥0.05: 2/6, valeurs [0.034, 0.01, 0.144, 0.019, 0.638, 0.02]
  SEQd−MIX [deep] : moyenne +0.070, ≥0.05: 1/6, valeurs [0.005, 0.005, 0.034, 0.001, 0.371, 0.001]
  → SEQd : non satisfait
  CUMd−MIX [longsh] : moyenne +0.133, ≥0.05: 2/6, valeurs [0.013, 0.006, 0.133, 0.009, 0.625, 0.009]
  CUMd−MIX [deep] : moyenne +0.069, ≥0.05: 1/6, valeurs [0.005, 0.006, 0.033, 0.0, 0.37, 0.0]
  → CUMd : non satisfait
Descriptif : cumulatif − séquentiel
 1000 CUMk−SEQk [vu] : moyenne -0.609, ≥0: 0/6, valeurs [-0.649, -0.33, -0.791, -0.462, -0.812, -0.611]
 1000 CUMd−SEQd [vu] : moyenne -0.588, ≥0: 0/6, valeurs [-0.709, -0.057, -0.809, -0.482, -0.828, -0.644]
 1500 CUMk−SEQk [vu] : moyenne +0.000, ≥0: 6/6, valeurs [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
 1500 CUMd−SEQd [vu] : moyenne +0.000, ≥0: 6/6, valeurs [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

## Verdicts (critères figés)
- **TD1, la charge bilatérale plutôt que la profondeur (R4) : non satisfait (3/6).**
  - Partie (a), profondeur sans effet à charge fixée, satisfaite dans **6/6** : écart d ≥ 9 − d ≤ 5 entre −0,03 et +0,04.
  - Partie (b), effet de la charge ≤ −0,10, satisfaite dans 3/6 : effets de −0,08 à −0,15.
  - Tableau poolé (R4) : b = 1 → 0,94 ; b = 2 → 0,86–0,92 ; b = 3–4 → 0,85 ; b ≥ 5 → 0,79–0,85. Pour chaque charge, l'exactitude est **indépendante de la profondeur**.
- **TD2, diversité des parenthésages : satisfait.** R6 − C6 = +0,80 (long peu profond) et +0,69 (profond inédit), 6/6. Entraîné sur des peignes gauches seulement, l'opérateur réussit les peignes gauches (1,00) et échoue sur toute autre forme (0,16–0,37).
- **TD3, exposition à la charge bilatérale : satisfait (5/6).** S8 − R4 = +0,10 à +0,27 sur « long peu profond ». Une exécution S8 n'apprend pas : vu 0,83, −0,37.
- **TD4, l'organisation seule permet l'apprentissage (1 000 mises à jour)** :
  - **SEQk et SEQd satisfaits, 6/6 (+0,70)** : vu 1,00, profond inédit 0,99–1,00, long peu profond 0,96–0,99.
  - CUMk et CUMd non satisfaits (+0,09 et +0,11). MIX : 0,17–0,51.
- **TD5, l'organisation améliore la généralisation (1 500) : non satisfait** pour tous les régimes (2/6). À 1 500, MIX est déjà au plafond dans 5/6 ; dans la 6e exécution, où MIX généralise mal (0,36), tous les curricula corrigent (+0,63).

## Interprétation
1. **La « profondeur » n'est pas le facteur.**
   - À charge bilatérale égale, des arbres plus profonds ne sont pas plus difficiles. Les peignes à d = 15 sont résolus à 0,87–0,98 avec un entraînement en d ≤ 3.
   - Ce qui coûte, c'est de composer **deux arguments eux-mêmes composés de taille inédite**. Un apprentissage où cela apparaît (R6, S8, U6) généralise à K = 16 et d = 15.
   - Cela **nuance l'interprétation de la phase 0 de SEG-05.** Les erreurs longues sous parenthésage aléatoire, alors que le pli gauche réussissait, s'expliquent par la charge bilatérale autant que par la profondeur.
   - La phase 0 n'est pas réécrite : la mesure « profondeur ≥ 6 » y est exacte, mais confondue avec la charge. Un erratum d'interprétation est proposé : `ERRATUM_V21_SEG05_PHASE0_PROFONDEUR.md`.
2. **La diversité des formes est nécessaire.** C'est la confirmation la plus nette (TD2).
3. **Curriculum : le séquentiel strict aide l'apprentissage initial, pas le cumulatif.**
   - À budget limité, trier les expériences du plus court au plus simple (SEQk, SEQd) permet d'apprendre là où le mélange échoue. Cela réplique et renforce D1 de DEV-SEG.
   - Le cumulatif, tel qu'implémenté (premières expositions précoces, expositions suivantes étalées), ne place pas assez de répétitions simples au début.
   - Quand le budget suffit, l'ordre n'a pas d'effet sur la généralisation, sauf pour rattraper un échec de MIX.
4. Les cohérences d'une même séquence sous plusieurs profondeurs suivent la même logique : R6 et U6 sont à 0,95–1,00 ; R4 à 0,34–0,74, B6 à 0,65–0,83 et C6 à 0.

## Limites
- Constituants fournis ; groupe à 6 éléments.
- Le transfert de ces conclusions à SEG-05, avec unités découvertes et état initial en feuille, reste à tester. Proposition : entraîner SEG-05 avec K ≤ 6 et un curriculum séquentiel, puis évaluer par charge bilatérale.
