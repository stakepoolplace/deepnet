# REPORT V21 — DEV-SEG : régimes développementaux D0–D3 à contenu identique — 2026-12-06
Protocole figé : `PREREGISTRATION_V21_DEVSEG.md` (`freeze-seg05-devseg.txt`).
- 48 exécutions (2 bibliothèques × 4 régimes × 6 unités), journaux `devseg/`, analyse `seg05/analyze.py dev`, synthèse `devseg/summary.txt`.
- Contenu identique entre régimes (contrôlé : mêmes éléments, mêmes expositions). Seule l'organisation change.

## Résultats (moyennes sur 6 unités)

### S2
| régime | K8+K10 aléatoire (moy) | K8 a/g/e | K10 a/g/e | K6 | K1-4 | prof ≤4 / 5-6 / ≥7 | T3b | F1 | vrais | secs |
|---|---|---|---|---|---|---|---|---|---|---|
| D0 | 0.900 | 0.92/0.98/0.93 | 0.88/0.97/0.88 | 0.96 | 0.998 | 0.97/0.89/0.89 | 0.873 | 0.922 | 15.0 | 126 |
| D1 | 0.991 | 0.99/1.00/1.00 | 0.99/0.99/0.99 | 1.00 | 1.000 | 1.00/0.99/0.99 | 0.904 | 0.949 | 15.0 | 123 |
| D2 | 0.848 | 0.88/0.97/0.90 | 0.82/0.95/0.84 | 0.94 | 0.996 | 0.96/0.86/0.86 | 0.874 | 0.923 | 15.0 | 113 |
| D3 | 0.926 | 0.95/0.99/0.96 | 0.91/0.98/0.92 | 0.98 | 1.000 | 0.99/0.93/0.90 | 0.857 | 0.918 | 15.0 | 113 |
S2 D1−D0 généralisation K8/K10 : Δ moyen +0.091, positifs 6/6 → satisfait | T3b Δ +0.031 (5/6) → non satisfait | vrais mots Δ +0.00 | prof≥7 Δ +0.105
S2 D2−D0 généralisation K8/K10 : Δ moyen -0.052, positifs 2/6 → non satisfait | T3b Δ +0.001 (4/6) → non satisfait | vrais mots Δ +0.00 | prof≥7 Δ -0.023
S2 D3−D0 généralisation K8/K10 : Δ moyen +0.026, positifs 5/6 → non satisfait | T3b Δ -0.016 (1/6) → non satisfait | vrais mots Δ +0.00 | prof≥7 Δ +0.008

### S4
| régime | K8+K10 aléatoire (moy) | K8 a/g/e | K10 a/g/e | K6 | K1-4 | prof ≤4 / 5-6 / ≥7 | T3b | F1 | vrais | secs |
|---|---|---|---|---|---|---|---|---|---|---|
| D0 | 0.988 | 0.99/1.00/1.00 | 0.98/0.99/0.98 | 1.00 | 1.000 | 1.00/0.98/0.95 | 1.000 | 1.000 | 15.0 | 116 |
| D1 | 0.989 | 0.99/0.99/1.00 | 0.98/0.98/0.98 | 1.00 | 1.000 | 1.00/0.99/0.98 | 1.000 | 1.000 | 15.0 | 110 |
| D2 | 0.971 | 0.98/0.99/0.99 | 0.96/0.98/0.97 | 0.99 | 1.000 | 1.00/0.98/0.95 | 1.000 | 1.000 | 15.0 | 106 |
| D3 | 0.985 | 0.99/1.00/1.00 | 0.98/1.00/0.99 | 1.00 | 1.000 | 1.00/0.99/0.98 | 1.000 | 1.000 | 15.0 | 89 |
S4 D1−D0 généralisation K8/K10 : Δ moyen +0.001, positifs 4/6 → non satisfait | prof≥7 Δ +0.028
S4 D2−D0 généralisation K8/K10 : Δ moyen -0.016, positifs 2/6 → non satisfait | prof≥7 Δ +0.000
S4 D3−D0 généralisation K8/K10 : Δ moyen -0.002, positifs 2/6 → non satisfait | prof≥7 Δ +0.028

## Verdicts (critères figés)
- **S2 (proposition statistique et sélection, autonome)** :
  - **D1 (curriculum par longueur) − D0** sur K8/K10 inédits : **+0,091, 6/6 positifs. Satisfait.** Profondeur d'arbre ≥ 7 : +0,105.
  - D2 (répétition avec variation) : −0,052, 2/6. Non satisfait.
  - D3 (comparaison apparentée) : +0,026, 5/6. Non satisfait (seuil 0,05).
  - **Segmentation** (T3b) : aucun régime ne satisfait le critère (D1 +0,031, 5/6). Vrais mots actifs identiques (15/15 partout).
- **S4 (mots exacts, privilégié)** : aucun effet (|Δ| ≤ 0,016). Le plafond est atteint dès D0 (0,988).

## Interprétation
1. **Le régime développemental agit sur la composition profonde, pas sur la segmentation.**
   - À contenu identique, présenter les flux du plus court au plus long améliore la généralisation à des longueurs inédites, quand les unités sont celles découvertes (S2).
   - Il ne change ni la bibliothèque ni la localisation des unités.
   - C'est cohérent avec la phase 0 : l'erreur longue venait de la profondeur de composition.
2. **Le plafond de S4 limite l'interprétation.** L'absence d'effet en S4 ne montre pas que le curriculum est inutile pour l'opérateur : en D0, S4 généralise déjà (0,99).
   - L'effet S2 apparaît là où les regroupements raccourcissent les arbres d'entraînement.
   - Hypothèse post hoc : le curriculum compense une exposition réduite aux arbres profonds.
3. Entraîner jusqu'à K = 6 (contre 4 dans SEG-04) suffit déjà à relever D0 en S2 : 0,90 sur K8/K10, contre 0,82–0,86 à K = 8 exact dans SEG-04.
4. **Pas de bénéfice de la répétition avec variation, ni de la comparaison**, sous cette forme : adjacence dans le même lot, sans objectif explicite de comparaison. Un objectif de contraste explicite n'a pas été testé.

## Limites
- 6 unités, un seul instrument, exploratoire.
- La généralisation est mesurée à K = 8 et 10, au-delà de K_max = 6 de l'entraînement.
- D1 trie toutes les époques : c'est un curriculum fort. Les variantes (cumulatif, par blocs) ne sont pas testées.
