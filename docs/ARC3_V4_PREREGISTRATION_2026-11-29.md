# Préenregistrement — ARC-AGI-3 v4 : intention, modèle du monde et métacognition (29 novembre 2026)

Rédigé après le développement et **avant** toute partie sur les jeux tenus à l'écart. Les résultats seront publiés même si
les hypothèses sont réfutées. Référence : v3 (`experiments/benchmarks/arc3-rcrn-20261129`, mode `rcrn`).

## Partition (fixée avant tout diagnostic, `experiments/benchmarks/arc3-v4-20261129/SPLIT.md`)

- Développement (12) : ar25 bp35 dc22 ft09 g50t ka59 lp85 ls20 r11l sc25 sp80 vc33 — diagnostic et réglages autorisés,
  graines de développement 97, 98, 99 uniquement.
- **Tenus à l'écart (13)** : cd82 cn04 lf52 m0r0 re86 s5i5 sb26 sk48 su15 tn36 tr87 tu93 wa30 — aucune image ni trace
  inspectée ; seuls les nombres de niveaux de v1–v3 avaient été vus (contamination déclarée).

## Diagnostic qui a motivé v4 (jeux de développement)

- v3 consacre 85 à 98 % de ses actions à tester une action nouvelle là où il se trouve : une marche aléatoire sans
  répétition, recommencée depuis l'état initial à chaque vie (vies de 60 à 130 actions).
- Avec 4 fois plus d'actions (8 000), v3 passe de 11 à 12 niveaux : l'exploration brute est saturée ; les niveaux 2 et suivants
  demandent des séquences longues et précises.

## Architecture v4 (mode `v4`)

Conserve la perception, la carte cognitive et le réseau RCRN de v3, et ajoute :

1. **Modèle du monde appris et planification en imagination** (simulation prospective) — `WorldModel` :
   - **effet local factorisé** : une action ne réécrit qu'une région R_a. La réécriture est une table exacte indexée par le
     contenu de R_a, élargie par dilatation si elle est incohérente ;
   - **transport de cellules** : chaque cellule réécrite reçoit le contenu d'une source unique, identifiée par la signature de
     sa séquence de couleurs, avec la source la plus proche en cas d'égalité ; à défaut, la cellule suit sa propre table de couleurs.
   Chaque règle n'est retenue que si elle reproduit toutes les observations de l'action. Recherche best-first en imagination
   (au plus 1 000 expansions) vers l'état prédit de plus haute valeur **jamais vu en réalité**, adopté s'il dépasse la valeur
   courante de 0,5. Le plan est exécuté et abandonné au premier démenti. Après une imagination infructueuse, l'attente avant la
   suivante double (8 à 64 actions).
2. **Inférence d'intention comme sélection d'hypothèses** — `GoalModel` :
   - **répertoire de 7 intentions génériques** :
     - rapprocher les objets de même couleur mais de forme différente (Gestalt, restreint aux couleurs qui changent en jeu) ;
     - symétrie gauche-droite et symétrie haut-bas ;
     - moins d'objets ;
     - contacts entre objets de même couleur ;
     - inclusion d'un objet dans un autre de même couleur ;
     - appariement de formes identiques.
   - **validation** : après chaque niveau réussi, chaque hypothèse est testée par le **rejeu inverse** (exactitude par paires de
     son classement face aux distances observées à la victoire). Une hypothèse est gardée si son exactitude moyenne sur les
     niveaux réussis est ≥ 0,7, avec un poids de 2 × (exactitude − 0,5).
   - **correction apprise** : les distances entraînent, par classement avec l'autodiff RCRN, une correction résiduelle de la
     valeur (L2 = 0,05, au moins 30 états). Elle n'est utilisée qu'en complément d'une hypothèse validée.
   Avant la première victoire, et tant qu'aucune hypothèse n'est validée, aucun comportement dirigé par un but.
3. **Sélection** :
   - deux files alternées à la manière de LAMA : but (best-first, valeur − 0,1 × distance) et nouveauté (état ouvert le plus proche) ;
   - engagement vers une cible ;
   - persévération « course et culbute » : répéter une action tant qu'elle produit des états nouveaux ;
   - sortie « progrès » du réseau RCRN, apprise en ligne.
4. **Métacognition et vie** :
   - si la carte s'épuise sans victoire, l'agent affine ses actions (5 points de clic par segment), puis sa perception (sans masque) ;
   - il estime la durée de vie (compteur d'actions) et ne vise que des cibles atteignables avant la fin de la vie ;
   - une mort par épuisement du compteur n'est pas imputée à l'action.
5. **Retour arrière** : ACTION7 sert de retour en une action si elle se comporte comme une annulation, ce que l'agent vérifie ;
   sinon elle est abandonnée.

Contrainte maintenue : le moteur n'est jamais cloné ni interrogé. Toute prédiction vient du modèle appris à partir des
transitions exécutées. Les clics utilisent toujours des coordonnées entières de la grille : la faille signalée par Liew
(arXiv:2605.25931, clic sans coordonnées compté comme victoire) n'est pas utilisée.

## Résultats de développement (jeux de développement, graines 94–99, avant figement)

Niveaux réussis par graine sur les 12 jeux de développement :

| Configuration | Graines 94 → 99 | Total |
|---|---|---|
| v3 | 10 / 10 / 8 / 10 / 11 / 11 | 60 |
| v4 (imagination vers des états nouveaux, retenue) | 13 / 15 / 15 / 13 / 14 / 12 | 82 |
| v4, imagination vers tout état meilleur | 11 / 12 / 13 / 16 / 14 / 12 | 78 |
| v4 sans intention | 11 / 12 / 11 / 12 / 14 / 14 | 74 |

Le gain vient surtout de `lp85` (23 niveaux contre 6), où les rotations sont apprises comme transport de cellules.
Contrôles : `rcrn` reproduit exactement v3 ; les variantes v4 partagent le même réseau à 3 sorties et sont identiques jusqu'à
la première hypothèse validée.

## Conditions de l'évaluation (figées)

25 jeux, graines 1–3, 2 000 actions, mêmes règles qu'en v1–v3. 4 × 75 = 300 parties.
- `rcrn` : v3, référence.
- `v4` : architecture complète.
- `v4-noimagine` : sans modèle du monde ni planification en imagination.
- `v4-nogoal` : sans inférence d'intention, donc aussi sans imagination, qui exige un but.

Aucune variable d'environnement de diagnostic (`ARC_*`) n'est définie pendant l'évaluation.

## Hypothèses (sur les 13 jeux tenus à l'écart ; seuils non modifiables)

- **V1** : `v4` réussit au moins 25 % de niveaux de plus que `rcrn` (moyenne des 3 graines).
- **V2** (ablation imagination) : `v4-noimagine` réussit au moins 10 % de niveaux de moins que `v4`.
- **V3** (ablation intention) : `v4-nogoal` réussit au moins 10 % de niveaux de moins que `v4`.
- **V4** (efficacité) : sur les couples (jeu, graine) où les deux réussissent le niveau 1, le rapport médian
  actions(`v4`) / actions(`rcrn`) pour réussir le niveau 1 est ≤ 0,8.

Les résultats sur les 12 jeux de développement et sur les 25 jeux sont rapportés à part, à titre descriptif.
Une hypothèse non atteinte est rapportée comme réfutée.
