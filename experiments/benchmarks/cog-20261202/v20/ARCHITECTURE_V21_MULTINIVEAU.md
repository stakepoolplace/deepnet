# ARCHITECTURE V21 — interface multiniveau : des unités validées vers un niveau conceptuel supérieur — 2026-12-06 (nuit)
Directive « Généralisation associative, segmentation neuronale et développement cumulatif », §8. **Préparation seulement.**
- Aucune expérience intégrant tous les composants n'est lancée.
- Code : `fr.rcrn.icl.MultiLevel` (classes `/tmp/icl-rel59`), contrôles 6/6 (`multilevel/selftest-multilevel.txt`).

## Composants disponibles, avec leur état
| composant | code | état |
|---|---|---|
| Transformer prédictif élémentaire | `SequenceTransformer`, `AbsNet` (blocs causaux), `MlcGen2` (positions ABS/REL/NOPE) | position absolue apprise : limite démontrée (MLC-GEN) ; MLC-GEN2 en cours |
| Proposition d'unités | `Seg05.statCandidates` (référence), `NeuralProp` / `Seg07` N2 (règle conçue), `Seg07.CutPolicy` N3 (décision apprise, technique) | SEG-NEURAL en cours |
| Sélection fonctionnelle | `Seg05.utilities` / `selectRound` | SEG-04, SEG-05 |
| Réorganisation | `Seg06.reorgRound` (fusion, subdivision, domaine, modification, abandon) | SEG-05 R1–R3 satisfaits, R4 non |
| Composition récursive | opérateur TREE (`Abs03`, `Seg05.Model.comp`, `TreeDepth`) | TREE-01 (référence) ; TREE-DEPTH en cours |
| Mémoire associative | `RelMem`, MLC-S1 | S1 en confirmation (MLC-GEN2) |
| Acquisition cumulative | `AcqExt2`/`AcqExt3` | ACQ-EXT3 en cours |
| Consolidation par rejeu | `ReplayDistill`, `Seg08` (rejeu revérifié) | REP-DIST-02 ; CONS-UNIT en cours |

## Contrat d'interface (`MultiLevel.Lower`)
Le niveau inférieur expose :
- `parse(lettres)` : découpage par ses unités **validées** ;
- `validated(u)` ;
- `length(u)` ;
- `unitVector(u)` : vecteur de l'unité, **détaché** ; le niveau supérieur ne modifie pas le niveau inférieur ;
- `treeState(x0, lettres)` : état fonctionnel par composition récursive TREE ;
- `effectOf(u)` : conséquence d'exécution de l'unité. C'est une expérience, pas une étiquette.

`SegLower` adapte un modèle SEG-05 (bibliothèque et opérateur) à ce contrat, sans le modifier.

## Niveau supérieur (`AbsNet.HLevel` réutilisé)
- **Représentations propres** : projection et normalisation des vecteurs d'unités. Chaque unité est son propre segment (frontières EXACT). Les regroupements de niveau 2 pourront ensuite être appris (mode LEARNED d'HLevel) **sans changer le contrat**.
- **Attention propre** : blocs causaux sur la suite [x0 ; unités], avec plongement de **position de segment** (`slotPos`). Ce plongement est appris et absolu ; d'après MLC-GEN, à remplacer par du relatif ou du NOPE avant toute généralisation en longueur.
- **Objectif prédictif propre**, autorégressif sur la suite d'unités :
  - (a) l'état du préfixe après chaque unité ;
  - (b) l'effet de l'unité suivante.
  - Les cibles sont des conséquences d'exécution.

## Collaboration TREE ↔ combinatoire autorégressive (sans remplacement)
- **TREE** calcule l'état par composition récursive exacte de représentations de transformations, close sous composition (TREE-01).
- **Le niveau 2** apprend une combinatoire séquentielle sur les unités : prédiction, anticipation, et à terme proposition de regroupements conceptuels.
- **Points de contact prévus** :
  1. **Accord mesuré** : état final du niveau 2 contre racine TREE (`agreement`). Au contrôle technique, avec un modèle de 900 mises à jour et 150 pour le niveau 2, on obtient niveau 2 0,37 / TREE 0,64 / accord 0,38 ; ces chiffres ne sont pas une évaluation.
  2. **Cohérence optionnelle** : le dernier état du niveau 2 est rapproché de la racine TREE, détachée. Désactivée par défaut, elle ne modifie jamais le niveau 1.
  3. **À venir** : les segments appris par le niveau 2 deviennent des **candidats** soumis à la même sélection fonctionnelle et à la même réorganisation que les unités du niveau 1. La boucle est ascendante pour les propositions et descendante pour la validation.

## Portes avant toute expérience intégrée
- **G-a** : MLC-GEN2 confirme S1 avec un encodage non absolu. Sinon le niveau 2 garde un plongement de segment non généralisable.
- **G-b** : SEG-NEURAL N2 non inférieur à N1 sous réorganisation ; la proposition autonome est alors suffisante.
- **G-c** : CONS-UNIT fournit une révision locale qui conserve les unités valides. Sinon, un niveau 2 construit sur des unités instables hériterait de leur destruction.
- **G-d** : un pilote borné à deux niveaux, préenregistré séparément, avant toute combinaison avec la mémoire associative, l'acquisition cumulative et le rejeu.
