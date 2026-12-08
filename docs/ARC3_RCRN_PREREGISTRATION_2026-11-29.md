# Préenregistrement — architecture intégrée RCRN + carte cognitive pour ARC-AGI-3 (29 novembre 2026, v3)

Rédigé avant tout entraînement et toute partie jouée avec le réseau. Résultats publiés même si les hypothèses sont réfutées.
Référence : v2 (`experiments/benchmarks/arc3-graph-20261129`, mode `graph`, 16,00 niveaux de moyenne).

## Architecture

1. **Perception** (cortex visuel) : segments 4-connexes, barres d'état masquées (v2).
2. **Carte cognitive par niveau** (hippocampe) : graphe des états et transitions, navigation vers la frontière (v2).
3. **Réseau RCRN de prédiction des effets** (cortex associatif, copie d'efférence) : réseau relationnel sur l'autodiff Java de RCRN.
   - **Entrées** : chaque action candidate est décrite par
     - pour les clics : les caractéristiques du segment visé (couleur, taille, forme, position, jumeaux, fréquence de la couleur, bord, groupe a priori) ;
     - pour les actions simples : l'identité de l'action.
   - **Contexte relationnel** : moyenne des caractéristiques des actions de même couleur et de toute la scène (agrégation de type DeepSets).
   - **Sorties** : deux probabilités, « l'action change l'état » et « l'action mène à un état jamais vu ».
   - **Apprentissage** : en ligne, uniquement sur les transitions réellement exécutées dans la partie en cours, sans aucun préentraînement.
   - **Persistance** : le réseau est conservé d'un niveau à l'autre (transfert), alors que la carte est propre à chaque niveau.
4. **Sélection** (ganglions de la base) :
   - **Choix dans un état** : parmi les actions non testées autorisées, celle dont la valeur prédite est la plus haute.
   - **Valeur prédite** : P(nouvel état), ex æquo départagés au hasard.
   - **Groupes de priorité** : le groupe d'une action devient appris dès que le réseau a vu au moins 30 transitions.
     - P(changement) ≥ 0,5 donne le groupe 0 ;
     - P(changement) ≥ 0,2 donne le groupe min(groupe a priori, 1) ;
     - P(changement) < 0,05 donne le groupe max(groupe a priori, 3) ;
     - sinon l'action garde son groupe a priori.
   - Le reste de l'algorithme (frontière, seuil, morts, rappel du chemin gagnant) est inchangé par rapport à v2.

Taille : 3 × 38 = 114 entrées (action, contexte même couleur, contexte scène ; contexte à zéro pour `rcrn-norel`), couches 64→32→2 ;
les groupes appris sont recalculés toutes les 64 transitions (le classement dans l'état courant utilise toujours le réseau à jour) ; Adam, taux 0,01. Toutes les 8 transitions, 4 pas sur un lot de 64 tiré
d'une mémoire de 2 000 transitions (rejeu). Ces valeurs sont fixées ici et ne seront réglées que sur les jeux de développement.

## Développement et évaluation

- Jeux de développement (mise au point autorisée, graine 99 uniquement) : `ls20`, `vc33`, `ft09`, `lp85`, `sp80`
  (les jeux de l'article de référence). Les 20 autres jeux ne sont joués qu'à l'évaluation finale.
- Évaluation : 25 jeux, 2 000 actions, graines 1–3, aucune règle propre à un jeu, moteur jamais cloné ni interrogé.
- Conditions :
  - `graph` : v2 relancé, pour la reproductibilité ;
  - `rcrn` : architecture complète ;
  - `rcrn-reset` : réseau réinitialisé à chaque niveau, sans transfert ;
  - `rcrn-norel` : sans contexte relationnel.
  25 × 3 × 4 = 300 parties.

## Hypothèses et seuils (non modifiables après observation)

- **R1** : `rcrn` réussit au moins 10 % de niveaux de plus que `graph` (moyenne des graines), **et** n'en réussit pas moins que `graph` sur les 20 jeux hors développement.
- **R2** (efficacité) : sur les couples (jeu, graine) où les deux réussissent le niveau 1, le rapport médian
  actions(`rcrn`) / actions(`graph`) pour réussir le niveau 1 est ≤ 0,8.
- **R3** (transfert entre niveaux) : `rcrn-reset` réussit au moins 10 % de niveaux de moins que `rcrn`.
- **R4** (relationnel) : `rcrn-norel` réussit au moins 10 % de niveaux de moins que `rcrn`.

Le réseau apprend uniquement d'observations réelles. Un gain de R1 sera attribué au réseau, puisque c'est la seule différence
avec `graph` ; R3 et R4 testent quelles parties du réseau comptent.
