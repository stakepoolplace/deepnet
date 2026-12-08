# PROTOCOLE V21 — HCMT P6-ASSOC : frontières découvertes et récupération associative — préparation, 2026-12-07
**Non gelé, non lancé** (après le pilote 1). Outils implémentés et testés techniquement (`HcmtDiag2.p6Diag`, `-Dhcmt.p6diag=true`, `HcmtJointTest`).

## 1. Constat (échelle, J8 contre J7, ALL, 6 000 maj.)
- Frontières par surprise (N2) : ASSOC VAL 0,34, contre 1,00 avec frontières fournies.
- CTX conservé (0,98).
- La directive demande de ne pas supposer qu'une meilleure segmentation résoudra la difficulté associative.

## 2. Instrument
- ASSOC : `BOS (k v SEP | d SEP)* kq Q`. La clé interrogée kq est la **même fonction** que la clé de la paire, mais sa réalisation est tirée à nouveau : ce peut être le synonyme.
- La récupération exige donc une identité fonctionnelle de l'unité clé, pas une copie de forme.
- Distance clé–valeur = 1 unité avec les vraies frontières.

## 3. Causes à distinguer et mesures (`p6Diag`, VAL ASSOC, 400 épisodes)
| Cause candidate | Mesure / oracle |
|---|---|
| erreurs de découpage | précision et rappel des frontières découvertes, contre les vraies |
| erreurs à l'évaluation seulement | **oracle des frontières à l'évaluation** : vraies frontières imposées au modèle entraîné avec N2 (`oracle_frontieres_test`) |
| représentation des unités découvertes | **oracle des frontières à l'entraînement** (= bras PROVIDED, même architecture, même budget) ; sondes d'identité sur les unités découvertes qui coïncident avec un mot (`probes`) |
| perte des relations entre unités ; modification des distances clé–valeur | part des épisodes où clé et valeur sont **fusionnées** dans une unité découverte, ou **scindées**, avec l'exactitude conditionnelle de chaque cas |
| incompatibilité avec REL | exactitude selon la distance (en unités vraies) entre la requête et la paire ; comparaison H5+local (lecture associative REL) contre H3+local (attention conceptuelle seule) ; intervention « sans lecture associative » |
| perte du contexte nécessaire | même découpage, exactitude par distance ; transplantation de la requête |
| stabilité de l'identité dans plusieurs contextes | **transplantation inter-contextes** : vecteur de l'unité requête remplacé par celui d'une occurrence du même mot dans un autre épisode ; exactitude avant/après |
| oracle des associations | condition où la paire interrogée est la seule paire (m = 1, ajout d'instrument à déclarer) : isole la récupération de la recherche parmi plusieurs paires |

## 4. Plan (à geler)
- Bras : H5+local × {PROVIDED, SURPRISAL} ; H3+local × {PROVIDED, SURPRISAL}.
- ASSOC seul, mondes 1–3 × 1 graine, budget 6 000 (échelle) : 12 exécutions.
- `-Dhcmt.p6diag=true -Dhcmt.repdiag=false`.
- Lecture séparée de chaque cause ; aucune conclusion « segmentation » sans l'oracle des frontières à l'entraînement **et** à l'évaluation.

## 5. Essai technique
- Unités fournies : précision et rappel = 1, paires toutes « propres ».
- N2 à l'initialisation : précision et rappel < 1 (`hcmt/selftest-hcmt-joint.txt`).
