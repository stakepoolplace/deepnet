# Préenregistrement — ARC-AGI-3 v7 : transfert de contrôle appris et test d'hypothèses élargi (1er décembre 2026)

Rédigé **avant** toute partie d'évaluation v7. Précédé par la phase A (`ARC3_V7_PHASE_A_PREREGISTRATION_2026-12-01.md`,
`ARC3_V7_PHASE_A_RESULTS_2026-12-01.md`). Les résultats seront publiés même s'ils réfutent les hypothèses.
Répertoire : `experiments/benchmarks/arc3-v7-20261201/`.

## Ce que la phase A a établi et ce qu'elle n'a pas établi
- Oracle B (vraie condition de victoire, jeux générés de développement) : +29 % de niveaux. Sur ces jeux, le but limite v6.
- ka59 (jeu réel de développement, jamais passé par v6) : le but est exprimable (`inside_all`), mais le clic qui transfère le contrôle
  d'un bloc à l'autre n'est pas compris (4/81 et 1/2 prédictions justes). Une recherche exacte aveugle le résout en 11 actions.
- Les oracles C, D, E, F n'ont pas été réalisés ; la phase B (graphe de dépendances), la phase C (DSL de synthèse de buts), E
  (contrefactuel) et F (sous-buts) ne sont pas implémentées dans v7 : la phase A ne les justifie pas (voir « Périmètre »).

## Mécanismes de v7 (sur la base de v6 ; aucune règle propre à un jeu)

**M-S — transfert de contrôle (sélection exclusive) appris par les clics** (`ObjectModel.learnSelect`, `predictSelect`).
Quand un clic sur un objet de couleur c modifie des pixels à des positions fixes dans sa boîte (a → b) et, dans les autres objets
de même couleur et de même taille, les pixels qui valaient b aux mêmes positions (b → c'), la règle « le marqueur passe de
l'objet précédent à l'objet cliqué » est apprise. Deux confirmations la rendent fiable. Elle complète les règles de recoloration
de v6 et alimente le modèle d'effets utilisé par la planification. Base : copie d'efférence et sélection de l'objet contrôlé
(attention sélective), transfert de contrôle comme variable latente (Gershman & Niv).
Ablation : `v7-noselect`.

**M-W — test d'hypothèses élargi** : le nombre d'hypothèses de but dont le plan de test est évalué à chaque décision passe de 6 à 24
(`testWidth`). Elles sont classées par p/c (v6) ; le coût est la longueur du plan imaginé. Justification : à score égal, des
centaines de prédicats à couleurs sont à égalité d'a priori ; 6 candidats ne suffisent pas à atteindre le bon (observé sur ka59,
développement). Ablation : `v7-narrow` (6 candidats).

`v7-noselect-narrow` reproduit v6 exactement (vérifié sur 3 jeux générés de développement : niveaux, actions, plans, nœuds identiques).

## Périmètre (écarts assumés par rapport à la mission v7)
Les phases B (graphe de dépendances fonctionnelles), C (synthèse de buts par DSL), D (score d'expérience complet), E (contrefactuel)
et F (options hiérarchiques) ne sont pas implémentées. Raison : la phase A n'a mesuré que l'effet du but sur les jeux générés
(exprimables par construction) et un verrou de modèle sur ka59 ; elle n'a pas démontré de but hors grammaire sur les jeux réels.
Implémenter ces phases sans cette preuve ajouterait de la sophistication sans justification expérimentale, ce que la mission
interdit. Si les résultats de v7 montrent des jeux où la grammaire est le facteur limitant, la phase C sera la suite.

## Développement
- Jeux de développement : 60 jeux générés (graines 96–98) et 12 jeux réels de développement (graines 4–13). Les mécanismes ont
  été examinés sur ka59 et sp80 (développement). Aucune trame des 13 jeux réels tenus à l'écart n'a été examinée.
- Statut des données : les 13 jeux tenus à l'écart et les 56 jeux générés de test ont déjà servi à évaluer v1–v6 ; ils sont
  **des jeux de validation**, pas un test indépendant. Aucun jeu réel nouveau n'est disponible localement ni par clé API. La
  conclusion de la mission sur la généralisation à des jeux inconnus ne pourra donc pas être pleinement établie.
- Familles structurelles nouvelles : la dynamique de sélection (transfert de contrôle) existe déjà dans le générateur ; aucune
  famille structurellement nouvelle n'est ajoutée au générateur gelé de v5 pour éviter de le régler sur v7.

## Évaluation (après figement par addendum)
| Mode | Jeux réels de validation (13) | Jeux réels de développement (12) | Jeux générés de test (56) |
|---|---|---|---|
| `v7` | graines 4–13 | graines 4–13 | graines 1–3 |
| `v7-noselect` | graines 4–8 | graines 4–8 | graines 1–3 |
| `v7-narrow` | graines 4–8 | graines 4–8 | graines 1–3 |
Références existantes : `rcrn`, `v5`, `v6` (mêmes graines). 2 000 actions, 1 800 s, erreur ou délai = 0 niveau.

## Hypothèses (seuils fixés avant mesure ; « niveaux » = somme sur les jeux, moyenne sur les graines)
Seuil minimal pertinent : +15 % sur v6, car v6 n'a pas dépassé +7 % sur ces jeux et 13 jeux donnent une puissance faible ; un seuil de
+25 % n'est pas visé.
- **H1 (principale)** : jeux réels de validation, `v7` ≥ 1,15 × `v6` (10,2 → 11,7), IC 95 % bootstrap apparié (sur les jeux) de v7 − v6 > 0.
- **H2** : sur les mêmes jeux, `v7` ≥ 1,25 × `rcrn` (9,5 → 11,9), IC > 0.
- **H3 (M-S)** : jeux réels de développement, `v7-noselect` ≤ 0,9 × `v7` (graines 4–8) ; et ka59 : v7 > v7-noselect.
- **H4 (M-W)** : jeux réels de développement, `v7-narrow` ≤ 0,9 × `v7` (graines 4–8).
- **H5 (non-régression)** : jeux générés de test, `v7` ≥ 0,95 × `v6` (201,7 → 191,6).
- **H6 (efficacité)** : sur les jeux réels de validation, la médiane des actions pour gagner le niveau 1 de v7 n'excède pas 1,1 × celle de v6 (426).
- **H7 (acquisition du concept)** : précision des prédictions de clic du modèle objet, jeux réels de développement : v7 > v6.
Résultats décrits sans hypothèse : score RHAE approché, actions par niveau, plans démentis, erreurs internes, jeu par jeu.
Aucune absence de significativité n'est présentée comme une absence d'effet.
