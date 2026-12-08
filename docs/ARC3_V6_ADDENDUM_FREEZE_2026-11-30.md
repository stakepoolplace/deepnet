# Addendum — figement de v6 (30 novembre 2026)

Rédigé après le développement et **avant** toute partie sur les 13 jeux réels tenus à l'écart et sur les jeux générés de test.
Il ne modifie ni les hypothèses, ni leurs seuils, ni les conditions de `ARC3_V6_PREREGISTRATION_2026-11-30.md`.

## Code figé (sha256)

| Fichier | sha256 |
|---|---|
| `src/main/java/fr/rcrn/arc/ArcAgent.java` | `ef79c4477247898cfb2479395f38099564f4c775e8c9ce00530878489909b9ed` |
| `src/main/java/fr/rcrn/arc/ArcNet.java` | `6731fcd3f20ed1a08b7c098ca96481983305a5363e19bbb813c4cab4ed05c89d` |
| `src/main/java/fr/rcrn/arc/CognitiveMap.java` | `5faaf387290cba6e734bc1d86342b3308493d2caa79878c81e2b4cb7ee357686` |
| `src/main/java/fr/rcrn/arc/Goal.java` | `01a7857ee1744d5509dd692f9d00238655046b87a69cbff47f17bb0b4fd510f6` |
| `src/main/java/fr/rcrn/arc/GoalGrammar.java` | `29455f9bfe0efc976ef515bdfe38bbcb4e729d4bdf4cad6353f34ab88547885c` |
| `src/main/java/fr/rcrn/arc/GoalModel.java` | `c572b2376b20e0815e342ea21e9fe647532820ec3f4870136d78b9da222424c2` |
| `src/main/java/fr/rcrn/arc/Hedge.java` | `f1a3284e2cdad8e1ccb0e74f230d48c5583d93cab6634eae33d0be34d0dff160` |
| `src/main/java/fr/rcrn/arc/ObjectModel.java` | `45709b193a9f41e277a36e53c64c64f1edf1b4b84b49b9680133c3bc01680bcc` |
| `src/main/java/fr/rcrn/arc/WorldModel.java` | `b8c24c5f225f869d1e17ca552e4d393437abe34093a0414df066a5539755aca1` |
| `scripts/arc3_gen.py` (inchangé depuis v5) | `5c67d4d670b57c0c444fd09a8a2694ac777cdc2c170ee41407545241886d27cd` |
| `scripts/arc3_bridge.py` (inchangé) | `5eff83635359c414045b8b43bbea6a175a5b78e112a07a085fce98ff92d232c2` |

Les sources figées de v5 sont archivées dans `experiments/benchmarks/arc3-v5-20261130/frozen-src/`, avec des empreintes conformes
à son addendum.

Vérifications :
- le mode `v5` se reproduit à l'identique sur 5 jeux générés de développement (mêmes niveaux, actions, nœuds et plans) ;
- les tests unitaires passent : `ObjectModelCausalTest` (corps par destin commun, condition apprise, mémoire du fond) et les tests
  existants ;
- les quatre ablations tournent sans erreur.

## Développement

Jeux joués :
- jeux générés `dev-000` à `dev-059`, graines 96–98 ;
- les 12 jeux réels de développement, graines 4–13 ;
- trames examinées : ar25, ka59, ls20, sp80, g50t.

Aucun des 13 jeux réels tenus à l'écart et aucun jeu généré de test n'a été joué. Données dans
`experiments/benchmarks/arc3-v6-20261130/dev/` ; résumé : `python3 dev/summary.py`.

| Configuration | Jeux générés de développement (niveaux par jeu) | 12 jeux réels de développement (niveaux par graine) |
|---|---|---|
| v3 | 2,01 | 10,1 |
| v5 | 2,90 | 11,5 (8 plantages) |
| v6, série a | 3,38 | 14,2 |
| **v6, série b (figée)** | 3,27 | **14,5** |

Série b sur les jeux réels :
- 0 erreur interne ;
- 2 863 plans, dont 1 909 démentis (3 019 sur 4 006 en série a) ;
- au plus 58 s par partie (médiane 31 s).

Ablations, contrôle de fonctionnement sur dev-036 et lp85 seulement, aucune mesure : toutes tournent sans erreur.

## Réglages et changements faits pendant le développement (déclarés)

1. **M1** : M = 6 candidates, recherche de test de 60 expansions et 3 000 prédictions.
   - Ne sont testées que les hypothèses **plausibles**, dont le score est au plus 5 sous le meilleur. Sans cette borne, l'agent
     testait des hypothèses quasi impossibles en délaissant la bonne (dev-003).
   - Une hypothèse **non crédible**, satisfaite sans victoire ou ayant mené à une mort, est mise en attente pendant 60 actions.
   - Une hypothèse crédible reste poursuivie, et l'exploration continue autour, comme en v5.
2. **M2** :
   - corps par destin commun, et parties portées vérifiées **pixel par pixel**, car l'appariement de segments identiques qui
     glissent les uns sur les autres échoue (problème de l'ouverture, ar25) ;
   - condition apprise (couleur marqueur) prioritaire sur la règle sans condition ;
   - mémoire du fond par niveau ;
   - franchissement par couple de couleurs, et déplacement attendu non réalisé compté comme un blocage ;
   - la couleur laissée par un objet n'est apprise que sur les pixels qu'aucun objet déplacé ne recouvre ;
   - **danger** appris des morts : couleurs dans lesquelles l'objet entre, et couleurs **touchées** à l'arrivée, comparées aux
     arrivées sans danger (causalité de contact, sp80) ;
   - les transitions mortelles connues de la carte et les déplacements prédits mortels sont exclus des plans.
3. **M3** :
   - replanification immédiate, au plus 3 fois de suite ;
   - au-delà, l'attente double jusqu'à 64 actions : arbitrage entre planification par modèle et exploration selon la fiabilité
     constatée (Daw, Niv & Dayan, 2005) ;
   - précision des modèles suivie par type d'action.
4. **M4** :
   - la valeur de l'information est calculée pour au plus 24 actions par décision ;
   - un test bon marché donne d'abord la valeur 1 à toute action qu'aucun modèle ne couvre, et 0 à une action prédite mortelle.
     Sans ce test, les actions à l'effet inconnu n'étaient plus prioritaires (dev-036) ;
   - stratégie mixte uniforme entre les deux styles de clic : aucun style pur n'a été comparé ni retenu ;
   - la persévération reste conditionnée par la surprise (v5).
5. **Robustesse (v6 seulement)** : une exception interne ne termine plus la partie ; l'agent joue alors une action au hasard, et
   l'exception est comptée dans `internalErrors`.
6. **Hors champ** : le but de ls20 (« la forme portée égale le motif de la cible ») n'est pas exprimable par la grammaire, que le
   préenregistrement interdit d'étendre. Il n'est pas traité.

## Ordre d'exécution

1. `run-gen.sh` : 840 parties sur les jeux générés de test.
2. Ensuite seulement, `run-real.sh` : 510 parties sur les jeux réels, 4 en parallèle, sans autre calcul.
3. `analyze.py`, écrit avant toute partie de test.
