# Bilan quantitatif complet d'ABS-03 (2026-12-06)
Sources : `REPORT_V21_ABS03.md` (verdicts figés, inchangés), journaux `abs03/P3`, `abs03/P3b`, `abs03/P3c` ; tables par graine générées : `abs03/bilan/table_complete.md` (grille ktr=4, 1 500 mises à jour, 11 conditions × 3 graines : K1–K8, paires retenues, états intermédiaires, permutations, substitutions, cosinus), `abs03/bilan/table_ktr2.md`, `abs03/bilan/per_seed_length.md`. Mesures postérieures (exploratoires) : interventions `abs03/bilan/INT_*`, injection comme unité `abs03/inject/`, autres lexiques `abs03/lexcheck/`. Revue critique : `REVUE_STRATEGIQUE_V21_2026-12-06.md`.

## 1. Par graine et par longueur (ktr = 4 ; entraînement K = 1–4, K = 5–8 jamais vus)
| Condition | K1–K4 (3 graines) | K5 | K6 | K8 |
|---|---|---|---|---|
| P2 SHARED (repli gauche partagé, réponse finale seule) | 1,00 partout | 1,00 ×3 | 1,00 ×3 | 0,99 / 0,99 / 1,00 |
| P2t TREE | 1,00 | 0,99–1,00 | 0,99 ×3 | 0,91 / 0,98 / 0,84 |
| P2i INDEP | 1,00 | **0,14–0,24** | 0,17 / 0,18 / 0,21 | 0,14–0,20 |
| P0 FLAT | K3 0,79–0,80 ; K4 0,34–0,38 | 0,14–0,24 | 0,14–0,17 | 0,16–0,20 |
| P3 / P3f / P4 / P5 | 1,00 | 1,00 | 1,00 | 0,99–1,00 |
| O1 / O3 (oracles de représentation) | 1,00 | 1,00 | 1,00 | 0,99–1,00 |
| O2 (état exact fourni à l'entraînement) | K3 0,20 | hasard | hasard | hasard |
Avec ktr = 2 (entraînement K ≤ 2) : P2 K3 0,29–0,36, K6 au hasard ; P4 K3 0,77–0,78 ; aucun bras au-delà de K=3. Autres lexiques (SHARED, graine 1, lex 3/5/11/23) : K8 0,995–1,000.

## 2. Compositions inédites
Paires adjacentes jamais vues (COMP_RETENUES) : SHARED 0,99–1,00 (K3/K4) ; FLAT 0,60–0,71 / 0,32–0,34. **Réserve (revue P6)** : pour un repli gauche, une paire retenue n'est qu'une suite de transitions déjà vues ; ce n'est pas une généralisation compositionnelle forte. Permutation de deux motifs adjacents (K6) : SHARED suit la nouvelle réponse à 0,99–1,00 (inertie ≤ 0,01) → l'ordre est utilisé.

## 3. Interventions sur les représentations (SHARED, 3 graines, post hoc)
Préfixe de 3 motifs, suffixe de 2 : remplacer z(préfixe) par le z d'un **autre préfixe de même produit** → 1,000 correct ; par celui d'un **préfixe de produit différent** → la prédiction suit le donneur dans 100 % des cas (0 % l'original) ; z nul → 0,15–0,16 (hasard). L'état z est donc **causalement suffisant et utilisé** pour la suite du calcul (pas de raccourci par une autre voie). INDEP : non interprétable (les modules des pas 3–4 ne sont jamais entraînés quand ktr=4).

## 4. Réutilisation des résultats intermédiaires
- Comme **état** (1er argument) : états intermédiaires décodables 1,00 jusqu'à K6 ; substitution d'une composition équivalente (EQUIV_COMPOSITION K6) 0,99–1,00 ; Δcos(z) produit égal − différent 0,55–0,64.
- Comme **unité** (2e argument, `leafInjection`) : **SHARED 0,61 / 0,73 / 0,79** contre 1,00 pour une unité primitive de même effet ; **TREE 0,97 / 1,00 / 0,98**. Le repli gauche ne rend pas ses résultats pleinement réutilisables comme constituants ; la réduction équilibrée (TREE), entraînée avec des composés dans les deux emplacements, le fait. C'est la principale correction d'interprétation de ce bilan.

## 5. Informations privilégiées fournies au modèle
| Information | Où | Conditions |
|---|---|---|
| Segmentation (frontières des mots) | entrée | **toutes** (grille et addenda) |
| Identité du mot de code | entrée | grille ; remplacée par les lettres du segment dans l'addendum B (L2–L4) |
| États intermédiaires exacts (cibles) | perte d'entraînement seulement | P3, P3f (décroissante) ; test de non-fuite à l'inférence |
| Représentation exacte des motifs (vecteur d'effet) | entrée | O1, O3 |
| État précédent exact | entrée d'entraînement | O2 |
| Cible vectorielle de fermeture | perte | O3 |
| Ordre des longueurs | organisation du flux | P4, D1 |
| Table de S3 | jamais dans un modèle autonome | références et cibles seulement |

## 6. Composition de constituants fournis ≠ découverte autonome
Tout ce qui précède porte sur des **constituants fournis** (frontières données ; identité ou lettres du segment données). Établi : à constituants fournis, un opérateur partagé apprend en < 1 min une composition ordonnée qui se généralise en longueur (K ≤ 4 → 8), sur 5 lexiques ; l'exposition à des arguments composés (K ≥ 3–4) est nécessaire ; des paramètres par étape ne généralisent pas. Non établi : la découverte des constituants (testée par SEG-01), la réutilisation d'un résultat comme constituant par le repli gauche (partielle), l'acquisition d'un concept nouveau (impossible à démontrer dans S3 : revue P2).
