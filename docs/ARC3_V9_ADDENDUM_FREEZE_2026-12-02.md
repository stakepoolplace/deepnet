# Addendum — figement de v9 (2 décembre 2026)
Rédigé avant toute partie d'évaluation ; ne modifie ni hypothèses ni seuils de `ARC3_V9_PREREGISTRATION_2026-12-02.md`.
| Fichier | sha256 |
|---|---|
| `ArcAgent.java` | `e51df74def8f8e26178576f2ebdcec58f55c5c81a36acd546fe650ee7562fe1a` |
| `GoalGrammar.java` | `5785f65ac47eb944c6aa8b4d5a945ab4aec67f8cc61cbdb4276921a7e6635034` |
| autres fichiers ARC, passerelles | inchangés depuis le figement de v8 |
Classes : `experiments/benchmarks/arc3-v9-20261202/classes/` (empreinte globale `4d527995…b0dd8a58`) ; sources : `frozen-src/`.
21 tests unitaires ARC passent. Reproduction à l'identique : v8 (lp85 graine 6) et les parties de développement v9 (ft09 6, lp85 5, dev-019 97).
## Développement (aucun jeu de validation joué)
- v9a (familles au coût 2 / 1) : jeux réels de développement 160 niveaux contre 144 pour v8 et 149 pour v7 (120 parties ; ft09 35 contre 10,
  sc25 18 contre 15, lp85 14 contre 25 ; IC 95 % par graine de v9a − v8 : [−2,9 ; +7,7]) ; jeux générés de développement 728 contre 738.
- v9 figée (coût +1 pour la construction, justifié par la longueur de description) : sur les 8 parties réelles et 18 générées refaites,
  ft09 13 niveaux (v9a 16, v8 4), lp85 6 (v9a 6, v8 9), « select + targets » 74 (v9a 70, v8 80). Pas d'autre réglage.
- Incident déclaré : une première compilation de la variante à coût +1 a échoué (commentaire mal placé) ; les parties lancées avec ces
  classes incomplètes ont été arrêtées et effacées avant tout résultat.
## Ordre d'exécution
`eval/run-eval.sh` : 168 parties générées, puis 250 parties réelles (validation puis développement), 4 en parallèle.
