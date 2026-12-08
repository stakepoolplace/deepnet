# Addendum — figement de v8 (1er décembre 2026)

Rédigé après le développement et **avant** toute partie d'évaluation (13 jeux réels de validation, 56 jeux générés de test, ablations).
Il ne modifie ni les hypothèses ni leurs seuils de `ARC3_V8_PREREGISTRATION_2026-12-01.md`.

## Code figé (sha256)
| Fichier | sha256 |
|---|---|
| `ArcAgent.java` | `b39cd0d6290cd17415759fb1139b3642fccead591bbb3c8a1795ab026b4bf8a7` |
| `GoalGrammar.java` | `58820bb1165d783ee7a5a9d744737f96fe7395074db115346b1f80135b2f9fb8` |
| `ObjectModel.java` | `dbf387f098e7143cfc96b8c63a5e50e611db7ec7764e6d2a5b61a631ae1c91f4` |
| `Goal.java` | `b63c5036ba1c00e6dc8a3ba681326eded9e3fcd2cf0c0ea2d75b563c1553fb95` |
| `ArcNet`, `CognitiveMap`, `GoalModel`, `Hedge`, `WorldModel` | inchangés depuis v6 |
| `scripts/arc3_bridge2.py` (nouveau) | `538d5dba3c5f6c2cee94293fe7793731abb37cd7c6ebf95bdc5523817136877e` |
| `scripts/arc3_gen2.py` (nouveau) | `ec0e6d15a6adef6c97a3a43c8c68b4124f3b99a2e262fd4a1e62879a029c3c5d` |
| `scripts/arc3_gen.py`, `scripts/arc3_bridge.py` | inchangés (empreintes v5/v6) |
Sources archivées : `experiments/benchmarks/arc3-v8-20261201/frozen-src/` (et celles de v7 dans `arc3-v7-20261201/frozen-src/`).
Classes : `experiments/benchmarks/arc3-v8-20261201/classes/` (empreinte globale `5f4d1f9e…4d23a673`), hors `target/`.
Vérifications : 19 tests unitaires des paquets ARC passent (dont `GoalGrammarTest.theObservedCompletedFrameCreditsABinaryGoal` et
`ObjectModelLocatedTest`) ; le mode `v7` se reproduit à l'identique avec les nouvelles passerelles (dev-003 graine 96, lp85 graine 4) ;
le code figé reproduit à l'identique les parties de développement v8d (dev-020, dev-041, dev-048, lp85, ka59).

## Développement (aucun jeu de validation joué)
| Étape | Jeux générés de développement (180 parties) | Jeux réels de développement |
|---|---|---|
| v6 série b | 589 | 145 (120 parties) |
| v7 | 571 | 149 |
| v8, image du niveau terminé seule | — | 32 contre 29 pour v7 (24 parties, graines 4–5) |
| v8b : + ordre informatif, début de niveau, correctif de boucle | 604 | 30 contre 29 (24 parties) |
| v8c : + confirmation | 673 | — |
| **v8d = v8 figée : + clics situés** | **738** (IC 95 % de v8 − v7 par jeu : [+34,7 ; +78,3] niveaux) | **144** (120 parties) |
0 erreur interne. Jeux réels de développement, v8 / v7 / v6 (10 graines) : ar25 13/14/15, bp35 10/10/10, dc22 10/10/10, ft09 10/10/10,
g50t 5/5/4, ka59 4/2/0, lp85 25/32/34, ls20 10/10/10, r11l 10/10/10, sc25 15/15/11, sp80 10/10/10, vc33 22/21/21.
**Constat à garder à l'esprit** : le gain des jeux générés (+29 %) ne se retrouve pas sur les jeux réels de développement (−3 %) ;
H1 est donc à risque. Les parties v8d de développement réel servent de résultats « v8, jeux de développement » (même comportement).

## Essais non retenus (déclarés)
1. Budgets de recherche ×4 (expansions, prédictions, états imaginés) : +3 % sur 83 jeux générés pour 2,3 fois le temps ; non retenu.
2. Budget d'imagination par niveau ×10 (lp85 graine 7) : aucun changement ; non retenu.
3. Agrégats « toutes couleurs » restreints aux couleurs dynamiques : 38 contre 39 niveaux sur 22 parties réelles ; retiré.
Aucun seuil ni hyperparamètre n'a été réglé sur les jeux de validation. ε = 0,05 a été fixé avant toute mesure.

## Ordre d'exécution
`eval/run-eval.sh` : 672 parties générées (v8 et trois ablations ; 56 jeux, graines 1–3), puis 505 parties réelles (v8 sur 13 jeux,
graines 4–13 ; ablations sur 25 jeux, graines 4–8). `analyze.py` est écrit avant.
