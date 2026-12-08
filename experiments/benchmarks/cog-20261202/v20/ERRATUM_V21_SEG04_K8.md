# ERRATUM V21 — SEG-04 : les mesures « K6 » et « K8 » portent sur K = 6–11 — 2026-12-06
Constaté pendant SEG-05 phase 0.
- Dans `Seg05.main`, `accT1(m, 6, 2, …)` et `accT1(m, 8, 2, …)` utilisent le mode 2 (LONG) d'`AbsWorld.gen`. Ce mode tire **K uniformément entre 6 et 11**, sans tenir compte des bornes passées (`int K = mode == 2 ? 6 + r.nextInt(NSUCC) : …`, avec NSUCC = 6).
- « K6 » et « K8 » de `REPORT_V21_SEG04.md` et de `seg04/V/REPORT_PHASE_V.md` sont donc deux échantillons (graines 1006 et 1008) de la **même** distribution K = 6–11, de moyenne 8,5.
- **Verdicts inchangés.** Le critère préenregistré « K8 ≥ 0,85 » a été appliqué à la mesure telle qu'implémentée, identique pour tous les bras. La comparaison avec la référence S4 reste valide.
- Le libellé « K = 8 » est inexact. Valeurs à K **exact** (`seg05/diag/`, n = 200, parenthésage aléatoire) :
  - S2 : 0,855 / 0,820 / 0,840 ;
  - S4 : 0,895 / 0,940 / 0,960 ;
  - S1 : 0,840 / 0,790 / 0,705.
  À K = 8 exact, S2 resterait sous 0,85 dans 2/3 unités. Le critère « unités fonctionnelles » ne serait toujours pas atteint (au mieux 1/3).
- Autres instruments : la recherche n'a trouvé ce motif que dans `Seg05`. `Abs03` mesure K4/K6/K8 par une fonction dédiée, non concernée.
