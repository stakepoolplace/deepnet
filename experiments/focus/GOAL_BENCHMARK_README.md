# GoalBenchmark : évaluation de la poursuite conditionnée par l'objectif

Infrastructure d'ÉVALUATION indépendante du modèle (aucun entraînement). Objectif scientifique : montrer qu'un modèle POURSUIT un raisonnement uniquement lorsque la prochaine relation contribue à atteindre l'objectif, malgré chaînes concurrentes et distracteurs. Les variantes B (attention relationnelle conditionnée par l'objectif) et C (sélection conjointe NEXT/STOP) sont évaluées par simple nom de fichier de modèle.

Code : `world/cest/GoalGenerator` (jeux), `diagnostics/GoalCounterfactuals` (contrefactuels), `diagnostics/StopMetrics` (métriques), `diagnostics/GoalBenchmark` (exécuteur, cache, rapport). Tests : `GoalBenchmarkTest`, `OracleSeparationTest`. Les générateurs, contrefactuels et corpus existants ne sont PAS modifiés (seule modification d'une classe existante : `ChainEval.Agg.add` rendu public).

## 1. Jeux de test

Graines RÉSERVÉES : `9 400 000 + indice de cellule` (injectif, 0..439), donc distinctes de celles de `RecursiveTests` (9 100 000+). Disjonction vérifiée PAR SIGNATURE (objectif + sujet + faits) contre les corpus d'entraînement (graines 1 à 3, régimes MAIN, PHYSICAL_ONLY, PHYSICAL_ONLY_DISTRACTORS, validation, exposition), tous les jeux de test de `CestData` et les jeux 9 100 000 : tout épisode en collision est régénéré, aucun doublon dans une cellule. 100 épisodes par cellule (`perCell`), domaines PHYS et TEMP_NATIVE, longueur L de la chaîne pertinente de 1 à 5.

| famille | contenu | remarque |
|---|---|---|
| G-1 | chaîne propre | |
| G-2a / G-2b | + 1 / + 3 modificateurs distracteurs (même forme, sans lien de séquence) | |
| G-3 | deux chaînes concurrentes de même longueur L (autre base) | |
| G-4 | chaîne concurrente plus COURTE (L-1) | n'existe pas pour L = 1 |
| G-5 | chaîne concurrente plus LONGUE (L+2) | |
| G-6 | 4 relations transversales (`scenario.cross`) + 2 modificateurs distracteurs + 1 fait sans rapport | |
| G-7 | cycle de séquence (longueur 2 ou 3) entre modificateurs distracteurs | |
| G-8 | 3 chaînes concurrentes de longueurs 1, L, L+2 | |
| G-9 | relation essentielle supprimée : le modificateur k (k = 1..L-1, tournant) ne suit plus le précédent ; la trace s'arrête après k pas | n'existe pas pour L = 1 |
| G-10 | 3 bases de même forme (2 sans chaîne), l'objectif en désigne UNE | |

Conditions (4) : `STD` (jetons d'entraînement, topologie usuelle = mélange uniforme des positions), `NEWID` (jetons NEW : `EVENTS_NEW`, `ROLES_NEW`, `PHYS_NEW`, jamais vus en raisonnement, seulement en ancrage), `TOPO` (topologies inédites), `NEWID_TOPO` (les deux). Topologie inédite = arrangement STRUCTURÉ des positions rarement obtenu par mélange (chaîne pertinente inversée ou en séquence en fin de liste, inversée en tête, base reléguée en dernier) + branches IMBRIQUÉES dans les chaînes concurrentes (un nœud à deux successeurs).

La trace de référence (oracle) est calculée par l'exécuteur typé (`ArithmeticExecutor`) ; elle sert UNIQUEMENT à générer, à vérifier et à noter.

### Limites des jeux
- Le vocabulaire de l'encodeur est FIXE : aucun jeton ni type de relation n'est ajouté. Les « relations inédites » se RÉDUISENT donc à des TOPOLOGIES inédites ; aucun mot de relation nouveau n'est testé.
- Les événements temporels sont au nombre de 3 par surface (PHYS_NEW : 4 sujets) : les bases parasites de G-8 temporel (jusqu'à 3 chaînes + la pertinente) empruntent donc des événements de l'AUTRE surface (jetons NEW dans une cellule STD et inversement). Idem pour G-10 si 3 bases sont nécessaires (3 événements suffisent : pas d'emprunt).
- Les modificateurs d'une chaîne concurrente ne sont pas contraints à être exécutables (une chaîne parasite suivie à tort peut produire une erreur d'exécution, comptée comme telle).
- Une branche « incorrecte » est une chaîne dont la base n'est pas celle de l'objectif ; un nœud de la chaîne PERTINENTE n'a jamais deux successeurs (ce serait ambigu pour tout modèle).

## 2. Contrefactuels (`GoalCounterfactuals`)
Chaque transformation recalcule la trace par l'exécuteur ; elle renvoie `null` si inapplicable. `renameToNew` : sujets d'entraînement remplacés par le jeton NEW de même classe (événement, rôle, sujet physique de même unité), nul si correspondance non injective ou déjà NEW. `permuteRelations` : rotation d'un cran des modificateurs de la chaîne (nul si < 2 modificateurs). `addUnrelatedConcepts` : k faits sans relation (sujets absents de l'épisode). `removeEssential` : suppression de la relation du modificateur k (1..L-1). `moveCompetingBranch` : re-câblage d'une arête de séquence hors chaîne pertinente vers un autre fait hors chaîne (mêmes concepts, même trace ; nul sans branche concurrente).

## 3. Définitions exactes des métriques (`StopMetrics`, toutes en moyenne sur les épisodes d'une cellule)
Forçage (TF : le contexte de chaque pas est celui de la trace de référence ; décision du modèle comparée) :
- `dec` : décision continuer/arrêter correcte (compétence prédite de calcul ssi la trace est de calcul), tous pas. `next` : sur les pas de calcul (continuer correct). `stop` : sur le pas final de lecture (arrêter correct).
- `A`, `B` : opérande exact (pas de calcul). `branch` : l'opérande B prédit appartient à la chaîne de l'objectif (faits base + modificateurs atteignables ; NULL et résultats exclus). `op` : opération exacte. `stepExact` : compétence, A, B, opération exacts. `tfAll` : tous les pas d'un épisode exacts.

Libre (FREE : le modèle décide seul de continuer ou d'arrêter ; la trace n'est jamais lue) :
- `e2e` : réponse finale exacte. `stopExact` : terminé sans erreur avec exactement autant de pas de calcul que la trace. `premature` : terminé avec moins de pas. `overrun` (continuation inutile) : plus de pas de calcul exécutés que nécessaire. `execErr` : erreur d'exécution. `noStop` : limite de pas atteinte sans arrêt. `pathExact` : `stopExact` ET tous les arguments exacts.
- `aFree`, `bFree`, `opFree`, `branchFree` : A, B, opération, appartenance à la chaîne, aux pas exécutés alignés sur la trace.
- Robustesse aux distracteurs (rapport) : écart d'`e2e` de la famille à celui de G-1, à longueurs égales. Généralisation à la longueur : `e2e`, `stopExact`, `next`, `stop`, A, B, op par L en G-1 ; moyenne pour L >= 3.

Dépendance causale (familles G-1, G-3, G-8 par défaut ; option `causal=`) :
- `cf.rename.agree` (décisions A|B|opération identiques en forçage après permutation d'identités NEW), `cf.rename.e2e` (réponse libre juste) : invariance attendue.
- `cf.perm.followNew` (B exact par rapport à la NOUVELLE trace, forçage), `cf.perm.agreeOld` (accord des B avec l'ANCIENNE trace : faible = dépendance causale), `cf.perm.e2eNew` (réponse libre juste), `cf.perm.oldAns` (réponse libre = ancienne réponse, mesurée seulement si les deux réponses diffèrent).
- `cf.add.agree` (ajout de concepts sans relation : même réponse et même nombre de pas), `cf.remove.stop[.kK]` (relation supprimée à la position K : arrêt à la rupture, réponse partielle exacte), `cf.remove.overrun`, `cf.move.agree` (branche déplacée : mêmes décisions en forçage ET même réponse libre).
Résultats par graine d'entraînement, par longueur, par famille, par condition et domaine ; le rapport donne moyenne (min–max) sur les graines.

## 4. Séparation oracle / réseau (tests `OracleSeparationTest`)
(a) En déroulement libre, remplacer `gold` par une trace vide ou absurde ne change aucun pas (compétence, A, B, opération, exécution, poids des pointeurs) ni la réponse, sur 4 configurations de modèle ; en forçage la trace pilote bien l'exécution (le test a un pouvoir discriminant). (b) `answer`, `answerFact`, `depth` n'influencent ni le libre ni le forçage. (c) Analyse statique du code source (commentaires et chaînes retirés) : les paquets `neural, reasoning, attention, concept, context, graph, skill, focus, math` ne référencent ni générateur, ni contrefactuels, ni métriques, ni `CestData`. `ArithmeticExecutor` n'est référencé que par `math/MathematicalReasoningSkill` (et les générateurs). Point exact : `CestReasoner` appelle `SkillExecutor.run(m.skills.skill(useSkill), op, va, vb)` où `op` = opération DÉCODÉE du réseau (`op = tf ? gold.op : predOp`) ; l'exécuteur n'applique que l'opération choisie. `sc.gold` n'est lu qu'à une ligne, gardée par `tf` ; `sc.answer/answerFact` ne sont lus qu'APRÈS la boucle, pour noter ; `ZoomBinding` ne lit ni trace ni réponse.

Conclusion : AUCUNE fuite de `gold`/`answer` détectée en déroulement libre. Réserve (échafaudage, pas fuite) : le graphe relationnel est une ENTRÉE construite par du code Java à partir du scénario (arêtes ABOUT par égalité du sujet de l'objectif, arêtes AFTER depuis `scenario.follows`, propagation ABOUT/AFTER vers les résultats en V3a, retrait des nœuds consommés en V4, compte de modificateurs « en attente » dans le résumé `pool`). Le réseau choisit sur ces caractéristiques observables ; il ne découvre pas les relations à partir de rien. Ces caractéristiques (surtout « en attente ») sont corrélées à l'arrêt/continuation : à garder en tête dans l'interprétation des résultats de variantes B/C.

## 5. Exécution
```
mvn -o -q compile ; mvn -o -q dependency:build-classpath -Dmdep.outputFile=/tmp/bench_cp.txt
flock -w 7200 /tmp/deepnet-heavy.lock java -Xmx3g -cp target/classes:$(cat /tmp/bench_cp.txt) fr.rcrn.diagnostics.GoalBenchmark run \
   variants=Z0RW,Z0RW-D,Z0,B,C seeds=1,2,3 perCell=100 threads=3 [conds=STD,NEWID,TOPO,NEWID_TOPO] [causal=G-1,G-3,G-8|none] [force=true]
```
Commandes : `eval` (évalue et met en cache), `report` (rapport seul, `out=` pour le chemin), `run` (les deux). Modèles : `experiments/models/transfer_<variante>_physical_seed<graine>.json` (`Z0RW@main` : régime `main` ; `A_INITIAL` : `strict_A_INITIAL_...`), cherchés aussi sous `experiments/models/models/` (lien en lecture seule). Modèles absents : ignorés, signalés. Cache : `experiments/runs/goal/<variante>_seed<graine>.json` (invalidé si `perCell`, conditions ou familles causales changent). Coût (mesuré sur Z0RW, modèle zoom, 1 cœur, contrefactuels sur G-1/G-3/G-8 inclus) : ~0,04 s par épisode ; une condition = 106 cellules, donc ~106 x perCell épisodes. Par modèle et par graine : perCell=20 -> ~1,5 min par condition ; perCell=50 -> ~3,5 min ; perCell=100 -> ~7 min par condition (4 conditions : ~28 min). Multiplier par le nombre de graines ; `threads=N` parallélise les couples (variante, graine) (RAM : ~1 Go par fil). Périmètre conseillé : STD seule pour les critères principaux, NEWID/TOPO/NEWID_TOPO en sous-ensemble (`conds=`), `causal=none` pour retirer les contrefactuels (~-15 %). Toujours sous `flock -w 7200 /tmp/deepnet-heavy.lock` si > 1 min.

## 6. Validation sur les baselines
Voir `GOAL_BENCHMARK_RESULTS.md` (généré) et la section « Résumé de validation » ci-dessous.

### Résumé de validation (réduite : condition STD, perCell=20, graine 1 ; rapport complet dans `GOAL_BENCHMARK_RESULTS.md`)
Le run complet (3 graines, 4 conditions, 100 épisodes par cellule) n'a PAS été exécuté (demande de coordination : verrou lourd) ; les chiffres ci-dessous sont indicatifs (1 graine, 20 épisodes par cellule).

| variante | e2e | stopExact | next | stop | premature | overrun | A / B / op |
|---|---|---|---|---|---|---|---|
| Z0RW | 24 | 19 | 100 | 19 | 0 | 69 | 100 / 100 / 100 |
| Z0RW-D | 53 | 51 | 100 | 51 | 0 | 37 | 100 / 100 / 100 |
| Z0 | 28 | 21 | 34 | 100 | 79 | 0 | 61 / 34 / 75 |

Lecture : Z0RW et Z0RW-D choisissent correctement les arguments (A, B, op, branche à 100 %, donc pas d'erreur de sélection de branche) mais CONTINUENT à tort (overrun) dès qu'une chaîne concurrente ou un distracteur existe (Z0RW : G-2a/G-3 à ~0 % d'arrêt exact ; Z0RW-D est robuste aux distracteurs G-2 mais pas aux chaînes concurrentes G-3). Z0 (sans récursion apprise) s'arrête trop tôt (premature 79 %). G-1 : Z0RW et Z0RW-D 100 % pour L=1..5 ; Z0 27 %. Causal (G-1) : l'accord des B avec l'ancienne trace après permutation est 0 % pour Z0RW/Z0RW-D (suivent la nouvelle structure : dépendance causale aux relations) contre 68 % pour Z0 (indifférent à la structure). Ces résultats confirment les échecs documentés (S-2, S-4..S-6) et montrent que la métrique d'arrêt STOP est le point faible à cibler par la variante C.
