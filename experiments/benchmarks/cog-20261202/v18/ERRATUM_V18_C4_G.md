# Précision C5 §1 — définition et agrégation de G (C4), sans modification des résultats

G était préenregistré (PREREGISTRATION_V18_C4.md) comme **moyenne, sur les environnements où Q_O − Q_A ≥ 0,15 (n = 18 sur 20), des ratios individuels** (Q_c − Q_A)/(Q_O − Q_A). Ce n'est pas le ratio des moyennes globales. Vérification (`c5/../c4_gcheck.py`, `c4-gcheck-output.txt`) :

| Condition | moyenne des ratios (préenregistré, n=18) | ratio des moyennes, mêmes 18 env. | ratio des moyennes, 20 env. |
|---|---|---|---|
| B3 | 0,545 | 0,517 | 0,522 |
| C | 0,320 | 0,345 | 0,272 |
| F | 0,558 | 0,518 | 0,480 |

Lecture : la valeur préenregistrée G(F) = 0,56 est une moyenne de ratios (dispersés : min 0,05, médiane 0,44, max 1,26 ; ratios > 1 possibles). Le ratio des moyennes donne 0,48–0,52 : le seuil G(F) ≥ 0,50 est donc **sensible à l'agrégation** (atteint sous la définition préenregistrée, à la limite sous l'autre). Le verdict C4 reste celui du préenregistrement ; la conclusion « G(F) ≈ G(B3) » est robuste aux deux agrégations.
