# PRÉENREGISTREMENT V21 — CONS-UNIT : conservation et révision des unités conceptuelles — 2026-12-06 (nuit)
Directive « Généralisation associative, segmentation neuronale et développement cumulatif », §7. Pilote exploratoire borné.
- Code : `fr.rcrn.icl.Seg08` (classes `/tmp/icl-rel57`, copie figée `/tmp/consunit-classes-frozen`), contrôles 6/6 (`consunit/selftest-seg08.txt`).
- Point de départ : le modèle **STAT_reorg** de SEG-05, reconstruit de façon déterministe avec le même code (`Seg06`) : 3 000 mises à jour, 5 rondes de réorganisation.
- **Changement du monde** (procédure de SEG-05) : 3 motifs tirés changent d'effet. Adaptation en 3 rondes de 300 mises à jour sur le monde changé (32 T1 + 16 T2 par mise à jour), plus la révision propre à chaque condition.

## Conditions
- **C0, réorganisation globale actuelle** (`Seg06.reorgRound`) :
  - toutes les unités sont réévaluées par leur utilité ;
  - fusion, subdivision, révision du domaine et modification de la représentation sont appliquées à toutes les unités ;
  - tous les plongements sont plastiques.
- **C1, réorganisation locale guidée par les erreurs de prédiction** :
  - **Détection** sur 150 flux frais par ronde. La prédiction isolée de l'unité, après l'état observé du préfixe, est comparée à la conséquence observée. Une unité est repérée si elle a au moins 3 occurrences et au moins 25 % d'erreurs. Les requêtes sont comptées.
  - Seules les unités repérées sont réévaluées : abandon si l'utilité est ≤ 0, réinitialisation de la représentation si la prédiction isolée est fausse, subdivision si elles sont incohérentes.
  - Seules ces unités, et les nouvelles, sont plastiques. Les autres plongements sont **exactement figés** ; l'opérateur reste plastique.
  - La liste des unités touchées **n'est pas fournie**.
- **C2** : C1 avec **rejeu diversifié**.
  - Tampon de 1 000 expériences anciennes à couverture équilibrée (au plus 40 par unité).
  - Chaque expérience est **revérifiée par exécution** dans le monde courant (1 requête) ; seules celles qui restent valides sont rejouées, 16 par mise à jour.
- **C3, contrôle** : C0 avec le même rejeu revérifié.
- **CO, oracle** : C1 où la liste exacte des unités touchées (vérité du générateur) remplace la détection.
- **CT, référence** : entraînement d'adaptation seul, sans aucune révision des unités.

## Mesures (vérité du générateur utilisée seulement pour l'évaluation)
- **Unités touchées** (contenant un mot dont le motif a changé) : corrigées (actives et correctes sur les 6 états), abandonnées, ou actives mais fausses. Les regroupements touchés, c'est-à-dire les conséquences indirectes sur les compositions, sont comptés à part.
- **Unités non touchées et correctes avant le changement** : conservées et correctes, ou abandonnées.
  - Le dénominateur corrige la réserve R4 de SEG-05 : seules les unités correctes avant le changement sont comptées.
- **Détection** (C1, C2) : rappel et précision par rapport aux unités touchées.
- **Performance** : K3 après adaptation, sur flux avec et sans motif changé, T3_BUDGET8 et vrais mots actifs.
- **Coûts** : requêtes de détection, de vérification du rejeu et d'expérience, mises à jour.

## Exécutions
6 conditions × lexiques 31, 37, 41 × initialisations 1, 2, soit 36.

## Critères
- **CU1, révision locale réussie** : pour C1 ou C2, taux de correction ≥ 0,80 **et** taux de conservation ≥ 0,90 dans ≥ 5/6 exécutions. Rapporté par condition.
- **CU2, local contre global** (C2 − C0) :
  - conservation ≥ +0,15 en moyenne, positive dans ≥ 5/6 ;
  - **et** correction ≥ −0,10 ;
  - **et** K3 après adaptation ≥ −0,03 en moyenne.
- **CU3, rejeu** : C2 − C1 et C3 − C0 sur la conservation et sur K3. Descriptif, avec le compte des signes.
- **CU4, détection** (C1) : rappel moyen ≥ 0,80 et précision moyenne ≥ 0,50.
- **Validité du critère** : CT, qui ne révise pas, ne doit **pas** satisfaire CU1, c'est-à-dire correction < 0,80 dans ≥ 4/6. Sinon, la mesure ne distingue pas conserver de réviser, et CU1 est déclaré non informatif.
- CO est la borne supérieure de la révision locale.

## Limites déclarées
- Les opérations restent symboliques ; la décision repose sur l'utilité et les erreurs de prédiction mesurées par le réseau.
- Un seul type de changement du monde : 3 effets modifiés.
