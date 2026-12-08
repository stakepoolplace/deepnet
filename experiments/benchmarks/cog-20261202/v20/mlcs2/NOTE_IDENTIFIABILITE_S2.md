# MLC-S2 — Note d'identifiabilité et erratum de référence (2026-12-07, avant toute suite)
Source : `fr.rcrn.icl.MlcS2Ident` (symbolique, sans entraînement) → `mlcs2/identifiabilite-S2.txt`. Espace d'hypothèses = celui du générateur : 12 transformations affines ±x + b (mod 6).

## 1. Identifiabilité
- **Deux démonstrations d'entrées distinctes** x1 ≠ x2 : la transformation est unique sauf si x1 − x2 = 3 (mod 6). Dans ce cas, +x + b et −x + b′ sont tous deux compatibles ; cela arrive pour 1 paire sur 5.
- **Épisodes du générateur** (S2, D9 ; le filtre d'unicité de la réponse est actif) :
  - transformation identifiée de façon unique : 0,922 ;
  - taille moyenne de l'ensemble compatible : 1,08 ;
  - réponse unique : 1,000 ;
  - plafond du solveur bayésien (vote sur l'ensemble compatible) : **1,000**.
  - Les 7,8 % d'épisodes où la transformation est ambiguë sont tous des épisodes où la couleur interrogée est celle d'une entrée démontrée. La réponse y est alors déterminée sans connaître la transformation.
- **Sans filtre** (transformation uniforme, k entrées distinctes, requête uniforme) :

  | k | transformation unique | plafond bayésien |
  |---|---|---|
  | 1 | 0 | 0,669 |
  | 2 | 0,800 | 0,933 |
  | 3 et plus | 1,000 | 1,000 |

  - Avec 2 démonstrations, 13,6 % des tirages bruts sont rejetés par le filtre d'unicité.
- **Conclusion** : S2 et D9, tels que générés, sont **identifiables au niveau de la réponse** (plafond 1,000). La transformation l'est dans 92 % des épisodes. L'échec des réseaux en développement (`REPORT_V21_MLCS2_DEV.md`) n'est pas dû à une ambiguïté de l'instrument.

## 2. Erratum de référence : raccourci de copie appariée
- **Le raccourci.** Si la couleur du mot interrogé est celle de l'entrée d'une démonstration de la fonction interrogée, la réponse est la sortie de cette démonstration. C'est vrai par construction, puisque les démonstrations portent sur d'autres mots, mais de couleurs éventuellement identiques.
  - Couverture : **0,385** (S2) et 0,386 (D9).
  - Exactitude de la copie appariée, avec le hasard ailleurs : **0,487**.
  - Sans identifier la fonction (vote sur toutes les démonstrations dont l'entrée a la couleur interrogée) : 0,443.
- **Ce qui est corrigé.** Les références « copies 0,156–0,197 » du brouillon de préenregistrement, du rapport de développement et des contrôles ne testaient que des copies non conditionnelles. L'énoncé « aucun raccourci de copie ne résout S2 » reste vrai au seuil de 0,95. Mais **un raccourci partiel atteint 0,49**, ce qui n'était pas signalé.
- **Le contrôle P1 ne détecte pas ce raccourci** : remplacer les démonstrations change aussi la sortie copiée.
- **Conséquences** :
  1. les exactitudes S2 de développement (M3 au mieux 0,385, M0 0,30) sont **inférieures** à ce raccourci. Elles ne prouvent aucune identification et ne permettent pas d'exclure l'usage partiel du raccourci ;
  2. toute évaluation future de S2, et des sous-tâches, rapporte l'exactitude **séparément** sur les épisodes « appariés » (couleur interrogée = entrée démontrée) et « non appariés ». Seuls les non appariés mesurent l'application d'une transformation identifiée ;
  3. le seuil de démonstration de S2 (≥ 0,95) n'est pas modifié. La sous-population non appariée doit elle aussi être ≥ 0,95, critère ajouté avant tout gel. C'est une précision, pas un abaissement.
- Les verdicts du rapport de développement restent inchangés : aucune maîtrise, budget non fixé, porte non franchie.
