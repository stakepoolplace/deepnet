# REPORT V21 — ACQ-01 (version symbolique), test technique — 2026-12-06
Code : `Acq01`, `Acq01Test`. Journal : `acq01/selftest-acq01.txt`. **Test technique de l'instrument, pas une expérience** : rien n'est neuronal ; aucune hypothèse cognitive n'est testée.
Principe : bibliothèque cumulative d'unités acquises (programmes sur 8 primitives de liste), validées sur de nouveaux arguments, dédupliquées par identité fonctionnelle ; trois étapes de longueur croissante (programmes de 2, 4, 8 primitives) ; solveur par énumération guidée avec budget d'évaluations.
Historique des révisions de l'instrument (documenté, avant toute lecture de verdict) : (1) la génération des tâches dépendait du mode (corrigé) ; (2) filtre d'irréductibilité ajouté (tâches d'étape ≥ 2 non équivalentes à un programme de longueur ≤ 6 sur primitives) pour éviter les tâches triviales ; (3) plafond de 300 tirages du filtre (la version sans plafond bouclait > 28 min).
Résultats finaux (13 PASS / 2 FAIL) :
| Cycle | étape 1 | étape 2 | étape 3 | évaluations moy. | réutilisation étape 2 → 3 | fausses généralisations |
|---|---|---|---|---|---|---|
| LIB (cumulatif) | 1,00 | 0,98 | **0,98** | 42 / 312 / 421 | 0,66 | 22,0 |
| NOLIB (budget égal) | 1,00 | 0,85 | 0,18 | 33 / 1 477 / 2 557 | 0 | 15,8 |
| BIGBUDGET (budget ×≈ 100) | 1,00 | 1,00 | 0,23 | 33 / 1 564 / 47 188 | 0 | 356,6 |
| MEM (mémorisation seule) | 0 | 0 | 0 | — | — | — |
Les deux échecs sont des seuils fixés a priori, non modifiés : NOLIB à l'étape 3 = 0,18 (> 0,15 : écart de 0,03) ; réutilisation 0,66 (< 0,80). Lecture : l'acquisition cumulative résout l'étape 3 (0,98) là où la recherche sans bibliothèque échoue même avec un budget ×18 (0,23) — avantage net de la réutilisation dans ce monde symbolique ; la réutilisation n'est toutefois pas aussi systématique que prévue (0,66). Les « fausses généralisations » (unités validées sur arguments d'acquisition mais incorrectes sur d'autres) sont plus nombreuses avec bibliothèque (22) que sans (15,8) : coût de la généralisation prématurée, non résolu. Aucune assimilation/accommodation isolée, aucun objectif composé n'est testé ici. Pas de version neuronale.
