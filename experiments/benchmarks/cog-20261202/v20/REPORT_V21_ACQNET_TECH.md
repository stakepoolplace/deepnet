# REPORT V21 — ACQ-01 neuronal : implémentation et tests techniques (constituants fournis) — 2026-12-06
Code : `AcqNet` (classes `/tmp/icl-rel36`). Journaux : `acqnet/`. **Technique, 1 graine, aucun critère confirmatoire** : il s'agit de vérifier que le cycle complet fonctionne et se mesure, pas de comparer des conditions.

## Choix de conception (issus de la revue stratégique)
- **Domaine S4** engendré par 3 transpositions adjacentes. 21 des 24 éléments ne sont réalisés par aucune primitive, donc une macro validée désigne un élément nouveau (revue P2 : dans S3, aucune acquisition ne peut être nouvelle).
- **Opérateur TREE** (composés dans les deux emplacements ; revue P1). Le repli gauche ne rend pas ses résultats réutilisables comme unités.
- **Cycle** : unités primitives fournies → composition apprise → validation fonctionnelle d'une macro par 20 requêtes à l'environnement sur des contextes nouveaux (seuil 0,9) → représentation → mémoire → réutilisation dans des compositions nouvelles, y compris des macros de niveau 2 définies sur des macros.

Conditions de mémoire :

| Condition | Ce qui est conservé |
|---|---|
| T | rien : réexpansion de la définition à chaque usage |
| R | résultats particuliers (contexte → issue), sans compétence |
| M | vecteur de la composition, compilé depuis la définition |
| P | nouvelle ligne d'embedding apprise par gradient depuis les seules issues observées, opérateur gelé |

## Résultats techniques
1. **Chaîne vérifiée avec l'oracle** (`exact`, composition = table).
   - T, M et P atteignent 1,000 partout.
   - R atteint 0,610 pour 2 unités et 0,377 pour 4 unités : les résultats mémorisés ne couvrent pas les contextes nouveaux.
   - Coût d'usage : M demande 4,0 compositions par item contre 9,3 pour T.
2. **Opérateur entraîné sur des arbres équilibrés : la fermeture échoue.**
   - L ≤ 6 : 1,00 ; L8 : 0,81 ; L12 : 0,57.
   - L'injection d'un composé comme unité, avec une forme d'arbre nouvelle, tombe à **0,337**.
   - **Aucune macro n'est validée** : 0/6 pour T, M et P. La validation fonctionnelle refuse correctement des représentations non réutilisables.
3. **Opérateur entraîné sur des parenthésages aléatoires (toutes formes) : la fermeture est obtenue.** Injection 0,997 (3 000 maj.) et 1,000 (8 000 maj.).

   | 8 000 maj. | macros validées niv. 1 / niv. 2 | réutilisation 2 unités / 4 unités / niveau 2 | compositions par usage | réels stockés |
   |---|---|---|---|---|
   | T | 5/6 ; 3/3 | 0,923 / 0,760 / 0,923 | 9,17 | 31 |
   | R | (pas de validation) | 0,610 / 0,377 / 0,420 | 0 (1,67 consultation) | 360 |
   | M | 5/6 ; 3/3 | 0,923 / 0,760 / 0,923 | **4,01** | 576 |
   | P | 6/6 ; 2/3 | 0,730 / 0,390 / 0,473 | 4,01 | 576 (+900 pas de gradient à l'acquisition) |

   À 3 000 mises à jour : T et M 0,863 / 0,597 / 0,903 ; P 0,773 / 0,323 / 0,520.

## Lecture (technique)
- **Le cycle 1–6 fonctionne** avec des constituants fournis, y compris une abstraction réutilisée pour une abstraction supérieure (niveau 2 sous M : 0,92).
- **M et T ont la même exactitude par construction**, puisque le vecteur stocké est celui que T recalcule. M divise par environ 2,3 le coût de chaque usage, au prix du stockage. M conserve bien une activation, mais une activation **utilisable comme unité avec des arguments nouveaux** parce que l'opérateur est clos. Ce n'est pas la mémorisation d'un résultat particulier, dont R est le contrôle.
- **P** apprend la représentation à partir des seules issues observées (20 requêtes), sans la définition. Sa réutilisation est plus faible, et dégradée à 4 unités. C'est la condition qui correspond à une compétence consolidée dans des poids à partir de l'expérience.
- **R** bénéficie de la finitude de S4 : 20 requêtes couvrent une partie des 24 contextes. Dans un domaine plus grand, R tendrait vers le hasard.
- **Limite principale de la réutilisation** : la généralisation en longueur de l'opérateur (L12 0,81), pas la mémoire.
- **Constat transversal** : le parenthésage aléatoire est ce qui donne un opérateur clos. C'est aussi la variante proposée pour SEG.
- **Non fait** : constituants découverts (SEG), plusieurs graines et domaines, préenregistrement d'une comparaison T/R/M/P (critères à fixer avant).
