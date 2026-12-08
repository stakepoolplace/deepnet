# Addendum — figement de v7 (1er décembre 2026)

Rédigé après le développement et **avant** toute partie d'évaluation (13 jeux réels de validation, 56 jeux générés de test, ablations).
Il ne modifie ni les hypothèses ni leurs seuils de `ARC3_V7_PREREGISTRATION_2026-12-01.md`.

## Code figé (sha256)
| Fichier | sha256 |
|---|---|
| `ArcAgent.java` | `2051b47175c4535c2552dca0456fb9fe3d67989637d8f406c32b80e559fd2e59` |
| `ObjectModel.java` | `e67eb4262177706537e94feea05d635e08ff3b9afe52972171f6d663eae2b3e2` |
| `ArcNet`, `CognitiveMap`, `Goal`, `GoalGrammar`, `GoalModel`, `Hedge`, `WorldModel` | inchangés depuis v6 (empreintes de l'addendum v6) |
| `scripts/arc3_gen.py`, `scripts/arc3_bridge.py` | inchangés |
Classes compilées : `experiments/benchmarks/arc3-v7-20261201/classes/` (empreinte globale des .class : `5898293e…8fca8b8c`), hors `target/`.

## Développement (jeux générés dev-000..059 graines 96–98 ; 12 jeux réels de développement graines 4–13)
| | v6 série b | v7 |
|---|---|---|
| Jeux générés de développement (niveaux, 180 parties) | 589 | 571 (−3 %) |
| Jeux réels de développement (niveaux, 120 parties) | 145 | 149 (+3 %) |
Erreurs internes : 0 des deux côtés. Réel : ka59 0 → 2 niveaux, sc25 11 → 15, ar25 15 → 14, lp85 34 → 32, g50t 4 → 5.
Les parties v7 de développement (graines 4–13) sont réutilisées comme résultats « v7, jeux de développement » de l'évaluation : même code.

## Changements faits pendant le développement (déclarés)
1. Premier essai v7 sur les jeux générés : 808 erreurs internes (dépassement de tableau dans `predictSelect` quand une règle apprise sur
   un objet est appliquée à un objet de même couleur mais plus petit). Le filet de sécurité de v6 les transformait en actions aléatoires
   (v7 189,3 contre 196,3, résultat invalide). Corrigé par un test de bornes, parties invalides archivées dans `dev/invalid-select-bug/`,
   développement relancé en entier.
2. Aucun réglage de seuil ni d'hyperparamètre après ce correctif.

## Constats de développement à garder à l'esprit
- Le transfert de contrôle fait gagner ka59 (niveau 1) mais le gain sur les jeux générés est nul ou légèrement négatif ; H5 (non-régression,
  seuil 0,95) est donc à risque.
- Aucune trame des 13 jeux de validation n'a été examinée.

## Ordre d'exécution
`eval/run-eval.sh` : 504 parties générées (v7, v7-noselect, v7-narrow ; 56 jeux, graines 1–3), puis 380 parties réelles
(v7 sur 13 jeux graines 4–13 ; ablations sur 25 jeux graines 4–8). `analyze.py` est écrit avant.
