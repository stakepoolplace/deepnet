# Revue stratégique V21 — problèmes non vus jusqu'ici (2026-12-06, après MLC-S)

Revue demandée par l'utilisateur. Les verdicts figés ne sont pas modifiés ; les vérifications nouvelles sont **exploratoires, post hoc** (journaux : `abs03/inject/`, `abs03/lexcheck/`, `seg01/smoke/`).

## P1 — Le repli gauche ABS-03 (SHARED) ne rend PAS ses résultats réutilisables comme unités (problème majeur)
Dans SHARED, z_k = Compose(z_{k−1}, feuille_k) : le résultat d'une composition n'entre jamais que dans le **1er argument** (l'état). Le critère (4) « fermeture/substituabilité » d'ABS-03 (EQUIV_COMPOSITION, cos z) ne testait que cet emplacement. Test direct (`Abs03.leafInjection`, 3 graines, 1 500 mises à jour, ktr=4) : on injecte z(a∘b) **à la place d'une feuille** (2e argument) :

| Architecture | K=8 | résultat composé utilisé comme unité | contrôle : unité primitive de même effet |
|---|---|---|---|
| SHARED (repli gauche, bras principal) | 0,985–1,000 | **0,61 / 0,73 / 0,79** | 1,00 / 1,00 / 1,00 |
| TREE (réduction équilibrée, même opérateur) | 0,94–0,98 | **0,97 / 1,00 / 0,98** | 0,99–1,00 |

(hasard 0,167.) **Conséquence** : la phrase « un opérateur dont les résultats appartiennent au même espace que ses arguments » est vraie pour TREE, seulement partielle pour SHARED. SHARED est fonctionnellement un réseau récurrent qui apprend un automate fini à 6 états (S3) : sa généralisation K≤4 → K=8 est celle d'un automate (résultat connu), pas la preuve qu'un résultat devient une unité. C'est TREE — où composés et primitives occupent les deux emplacements à l'entraînement — qui satisfait la propriété dont dépendent la segmentation hiérarchique (§5 de la directive) et ACQ-01 neuronal (§6). ABS-03 classait TREE « à la limite » (K=8 0,84–0,98) : c'est en réalité le bras le plus pertinent pour l'hypothèse centrale. **Action** : les protocoles suivants (SEG, ACQ neuronal) doivent mesurer l'injection dans l'emplacement d'unité et inclure un opérateur entraîné sur les deux emplacements.

## P2 — S3 ne permet pas l'acquisition d'un nouveau concept
Tout composé de S3 a le même effet qu'un des 6 éléments, déjà réalisés chacun par deux motifs primitifs. Mémoriser un composé ne peut donc pas étendre l'expressivité ; le gain possible est seulement un raccourci de calcul. Le cycle d'ACQ-01 neuronal (valider → représenter → mémoriser → réutiliser) n'a pas d'enjeu mesurable dans ce domaine : une « nouvelle unité » y est indiscernable d'une unité existante. **Action** : pour ACQ neuronal, utiliser un domaine où les composés sont réellement nouveaux, par exemple un groupe engendré par quelques générateurs (S4/S5, applications affines sur Z_n), où les composés atteignent des éléments qu'aucune primitive ne réalise. Y ajouter un **mot nouveau défini par une composition** (macro) et réutilisé ensuite sans être recomposé : c'est le test exact du cycle 1–6.

## P3 — « Découvrir des unités » = apprendre un lexique fixe ; pas de test de transfert
Chaque exécution apprend un seul lexique (`AbsWorld(17)` pour toute la grille ABS-03 ; ~18 mots de code aléatoires, préfixe-libres). Vérifié : le résultat principal se reproduit sur 4 autres lexiques (SHARED, graine 1 : K=8 0,995–1,000, `abs03/lexcheck/`). Mais avec des lettres aléatoires, aucun indice généralisable ne signale une frontière pour un mot jamais vu : la « découverte » des unités se réduit à mémoriser le lexique. De plus, les mots préfixe-libres rendent la frontière décidable en ligne, ce qui rend la segmentation anormalement facile. **Action** : distinguer explicitement (a) segmentation d'un lexique appris et (b) découverte d'unités nouvelles (critère : segmenter/réutiliser un mot introduit tard, en peu d'exemples ou en contexte). Seul (b) correspond à « des unités susceptibles de devenir des concepts ».

## P4 — La sonde « identité fonctionnelle » était non informative
La sonde linéaire sur la feuille à la frontière vraie donne 0,996 même pour la condition N (aucune segmentation : l'état courant contient tout le préfixe, donc le dernier mot est décodable). Un état courant passe donc ce test aussi bien qu'une unité. Nouvelle mesure (`Seg03.leafContext`) : cosinus de la représentation du **même mot après deux préfixes différents**. On obtient A 1,000 contre N 0,244 ; mots différents de même effet : A 0,975 contre N 0,03. C'est cette invariance au contexte qui caractérise une unité, et elle devient la mesure principale de SEG-01. Les sondes PROBE_IDENTITE_FONCTIONNELLE des rapports antérieurs (ABS-01, ABS-03) restent exactes mais ne prouvent pas l'existence d'unités.

## P5 — Le seul gradient de la réponse ne désigne pas une segmentation unique
La réponse ne dépend que du produit. Toute segmentation plus grossière (mots fusionnés) est donc fonctionnellement valide, au prix de mémoriser plus d'unités (≈ 18² paires). La segmentation « vraie » est la plus économique (principe de longueur minimale de description) : elle ne sera pas trouvée sans une pression d'économie ou de réutilisation. Un réseau récurrent sans segmentation (N) suffit d'ailleurs en principe, puisque la tâche est un langage régulier (automate lettres × S3). Constat pré-gel (graine 99, 3 000 mises à jour) : N K3 0,76 / K6 0,13 ; B (largeur fixe) K6 0,21 ; A 1,00 partout. À ce budget, la segmentation est donc utile mais non logiquement nécessaire. **Action** : interpréter F/E par les mesures d'unité (invariance au contexte, frontières, compatibilité avec un grossissement), pas par l'exactitude seule. Prévoir un bras « économie » (pression de réutilisation) si F trouve une segmentation grossière.

## P6 — Généralisation « compositions inédites » et IID trop faciles
- **Paires retenues.** Pour un repli gauche, une paire adjacente retenue (a,b) n'est qu'une suite de deux transitions (état, motif) déjà vues. Le test COMP ne mesure donc pas une généralisation compositionnelle forte.
- **Recouvrement entraînement/test.** Pour K≤4, l'espace des séquences (~10⁴–10⁵ en comptant les variantes) est du même ordre que 48 000 exemples d'entraînement. L'exactitude « vue » mesure donc en partie de la mémorisation.

Seules les longueurs inédites et les interventions sont probantes.

## P7 — Discipline statistique
- **Comparaisons.** Elles sont nombreuses, souvent à 3 graines, avec le critère « min > max » et des addenda post hoc. Le risque de faux positifs cumulés est réel et la puissance faible.
- **Graines.** Elles ne varient que l'initialisation et le flux, jamais le monde (lexique, lexSeed) : la variance inter-monde n'est pas estimée.

Recommandation : graine = (initialisation, lexique) pour les nouveaux protocoles ; un critère principal par protocole ; les autres mesures descriptives.

## P8 — Autres constats
- REP-DIST-02 : la révision réussit dans tous les bras, y compris sans consolidation. L'instrument ne teste donc pas la partie difficile, réviser une connaissance dont d'autres dépendent. Seule la conclusion sur la rétention est informative.
- MLC-S1 : l'échec à 2 000 mises à jour est compatible avec la transition tardive bien connue des têtes d'induction. Le diagnostic demandé (surapprentissage, référence exacte, récupération fournie contre apprise) doit précéder toute extension de budget.
- Seg03 utilisait `AbsWorld(1)` au lieu du lexique 17 d'ABS-03 : corrigé avant le gel (option `lex`, défaut 17).

## Conséquences pour la suite
1. SEG-01 : garder l'opérateur d'ABS-03 (repli gauche) comme référence pour la comparabilité. Mesure principale : invariance au contexte et frontières. Ajouter l'injection dans l'emplacement d'unité pour les étapes suivantes.
2. ACQ neuronal : TREE ou un opérateur entraîné sur les deux emplacements, dans un domaine à composés nouveaux, avec test de macro définie puis réutilisée.
3. Hiérarchie (§5) : un niveau supérieur ne peut prendre pour unités que des résultats qui passent l'injection dans l'emplacement d'unité, ce que fait TREE et pas SHARED.
