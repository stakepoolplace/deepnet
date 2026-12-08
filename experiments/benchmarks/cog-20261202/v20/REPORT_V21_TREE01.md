# REPORT V21 — TREE-01 : fermeture fonctionnelle dans les deux emplacements — 2026-12-06
Protocole figé : `PREREGISTRATION_V21_TREE01.md` (`freeze-tree01.txt`). 27 exécutions = 3 bras × 3 graines d'initialisation × 3 mondes indépendants (lexiques 17, 3, 5). Journaux `abs03/tree01/`, analyse `abs03/tree01/analyze.py`, `summary.txt`. Constituants (segmentation, identité des mots) **fournis**.

## Résultats (min–max sur les 9 exécutions par bras)
- uxc3 = unité ∘ composé de 3 ; c4xc4 = composé de 4 ∘ composé de 4 (profondeur 8 jamais vue) ;
- R6 = parenthésage aléatoire, K=6 ;
- IC = interchangeabilité, même produit → même prédiction ; ICd = produit différent → prédiction change (contrôle anti-effondrement).

| bras | K4 | K6 | K8 | uxu | c2xu | uxc2 | c2xc2 | c3xu | uxc3 | c3xc3 | c4xc4 | R4 | R6 | R8 | IC | ICd |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SHARED (n=9) | 1.00–1.00 | 1.00–1.00 | 0.98–1.00 | 0.96–1.00 | 0.99–1.00 | 0.68–0.84 | 0.60–0.82 | 0.98–1.00 | 0.60–0.77 | 0.60–0.76 | 0.55–0.78 | 0.62–0.80 | 0.42–0.50 | 0.21–0.33 | 0.64–0.77 | 0.85–0.94 |
| TREEbal (n=9) | 1.00–1.00 | 0.98–1.00 | 0.92–0.98 | 0.98–1.00 | 0.98–1.00 | 0.95–0.99 | 0.94–0.99 | 0.96–1.00 | 0.92–0.97 | 0.89–0.98 | 0.72–0.84 | 0.97–1.00 | 0.92–0.97 | 0.83–0.92 | 0.90–0.98 | 0.98–1.00 |
| TREErand (n=9) | 1.00–1.00 | 0.99–1.00 | 0.96–1.00 | 1.00–1.00 | 1.00–1.00 | 1.00–1.00 | 0.99–1.00 | 0.99–1.00 | 1.00–1.00 | 0.98–1.00 | 0.89–0.98 | 1.00–1.00 | 0.99–1.00 | 0.97–1.00 | 0.99–1.00 | 0.99–1.00 |

## Verdicts (critères figés)
- **T1 (TREE-rand vs TREE-bal)** sur le minimum de {u×c3, c3×u, c3×c3, c4×c4, R6, R8} : +0,177 en moyenne, 9/9 paires positives (+0,14 à +0,25). **Satisfait.**
- **T2 (TREE-rand vs SHARED, emplacement d'unité)** : u×c2 +0,259 et u×c3 +0,282, 9/9 positifs. **Satisfait.**
- **Fermeture fonctionnelle**, avec tous les emplacements ≥ 0,90, R6 ≥ 0,90, IC ≥ 0,95 et ICd ≥ 0,90 dans ≥ 8/9 exécutions :
  - **TREE-rand 8/9 : satisfait.** Le seul écart est c4×c4 = 0,89 dans une exécution.
  - TREE-bal 0/9 : c4×c4 entre 0,72 et 0,84, IC jusqu'à 0,90.
  - SHARED 0/9.
- SHARED est clos dans l'emplacement « état » (c×u 0,98–1,00) mais pas dans l'emplacement d'unité (u×c 0,60–0,84), et ne généralise pas aux parenthésages nouveaux (R8 0,21–0,33). C'est un automate séquentiel.
- L'interchangeabilité de TREE-rand n'est pas obtenue par effondrement : un produit différent change la prédiction dans 0,99–1,00 des cas.

## Interprétation et limites (préfixées dans le préenregistrement)
Trois niveaux sont à distinguer :
1. **Automate fini.** SHARED apprend un automate à 6 états lu de gauche à droite.
2. **Représentation de transformations close sous composition.** C'est ce qu'établit TREE-rand : les composés occupent indifféremment les deux emplacements, à toute forme et profondeur testées, et des composés de même fonction sont interchangeables.
3. **Abstraction fonctionnelle acquise.** Non établie ici : un groupe fini à 6 éléments, des constituants fournis, aucun élément nouveau.

Le parenthésage aléatoire est la pression d'entraînement qui produit le niveau 2, ce que corrobore ACQ neuronal sur S4. Mondes indépendants : 3 lexiques, 3 initialisations chacun.
