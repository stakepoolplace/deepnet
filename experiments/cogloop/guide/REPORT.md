# Guidage de recherche par un réseau appris — REPORT (ARRÊT à l'étape 0, négatif)

Worktree `/home/eric/git/deepnet-cog-guide`, branche `cog-guide`, paquet `fr.rcrn.cogloop.guide`. Protocole : `PREREGISTRATION.md` (commit 9ebfb3b, AVANT toute mesure). Aucun seuil modifié, aucun amendement. Aucune classe existante modifiée, CEST-15 inchangé, rien poussé. Validation seulement (TEST jamais touché). 133 tests `fr.rcrn.cogloop.**` verts (7 nouveaux).

## Verdict
**La règle d'arrêt pré-enregistrée de l'étape 0 est déclenchée ; la recherche guidée par le réseau (NET) n'a donc PAS été évaluée, par décision de protocole.** Le résultat est un NON-SUCCÈS : l'hypothèse n'est ni confirmée ni testée en bout en bout ; on n'a aucune preuve que le réseau améliore la recherche à évaluations égales, et l'étape 0 indique qu'il n'a guère de marge pour le faire. La règle (top-3 réseau < 0,80 OU top-3 réseau − top-3 aléatoire < 0,10) s'est déclenchée par le second terme : **top-3 du réseau 1,000 mais aléatoire 0,993 (écart +0,007)**. Honnêteté sur la cause : ce n'est pas une couverture « mauvaise », c'est une métrique non discriminante (sur ces états, presque toute action légale est optimale ou équivalente), ce qui rend la réserve du diagnostic « top-3 = 99,7 % » peu informative, et non confirmée au sens d'un réseau mauvais.

## Étape 0 (VAL_CAL, 14–19 tâches, politique 2b FULL graines 1–3, 5 709 états distincts, 5 288 prouvés à P = 100 000, 4 006 prouvés et faisables)
Couverture = part d'états où une action légale de valeur optimale est dans les K mieux classées (états prouvés) :
| K | réseau | ordre par défaut du solveur | glouton (1re) | aléatoire (exact) |
|---|---|---|---|---|
| 1 | 0,957 | 0,954 | **0,982** | 0,812 |
| 2 | 0,998 | 0,983 | 1,000 | 0,970 |
| 3 | 1,000 | 0,996 | 1,000 | 0,993 |
| 5 | 1,000 | 1,000 | 1,000 | 1,000 |
Lectures : (1) le diagnostic est confirmé sur grandes instances (top-3 ≈ 1,0 ; top-1 0,957 ≥ 0,949 des petites instances) ; (2) mais le réseau n'est PAS meilleur que l'ordre par défaut codé à la main (0,957 vs 0,954) et il est moins bon que le glouton au top-1 (0,957 vs 0,982) ; seul l'écart au hasard est net en top-1 (+0,145) ; (3) l'argmax du réseau est optimal dans 93,8 % des états faisables ; (4) dans 377/1 869 états faisables avec un START nécessaire légal, WAIT est parmi les actions optimales (attendre n'est pas toujours une faute) ; (5) stable par tranche de temps (t ≤ 5 : 0,941 ; 6–15 : 0,957 ; ≥ 16 : 0,964). Biais déclarés : états de survivants (la politique a déjà survécu), états prouvables (92,6 % des états), ensembles d'actions légales petits. Données : `results/step0_states.csv`, `results/step0_summary.txt`. La qualité de `hypo` sur VAL_CAL n'a pas été recalculée (AUC global 0,982 dans `diag/REPORT.md`, D2 couvrait VAL_CAL).

## Contrôle non appris (étape 3) : le temps récupérable par la règle « ne pas attendre »
`CTRL_NOIDLE` = politique 2b brute + règle CALCULÉE par l'exécuteur (si l'argmax est WAIT alors qu'un START nécessaire est légal, remplacer par le START nécessaire légal le mieux classé par le réseau). **CONTRÔLE NON APPRIS, pas un résultat du réseau** (il lit l'état exact). 10 modèles 2b FULL, VAL_CAL (40 inst.) et VAL_ID (60) ; même harnais (graine d'agent 1, paraphrases TRAIN).
| jeu | politique brute | + règle exécuteur (NOIDLE) | glouton | recherche sans réseau B84 (plafond dur, ordre par défaut) | idem, ordre glouton | SearchAgent B84 / B100 d'origine |
|---|---|---|---|---|---|---|
| VAL_CAL | 0,517 (sd 0,098) | **0,693** (sd 0,066) ; > brute pour 10/10 modèles | 0,700 | 0,675 | 0,700 | 0,675 / 0,600 |
| VAL_ID | 0,695 (sd 0,043) | **0,812** (sd 0,021) ; 10/10 | 0,833 | 0,817 | 0,800 | 0,817 / 0,850 |
La règle (1,4 remplacements/épisode sur VAL_CAL, 0,4 sur VAL_ID) récupère +17,6 points (VAL_CAL) et +11,7 (VAL_ID) SANS apprentissage supplémentaire, et rejoint le glouton (0,693 vs 0,700 ; 0,812 vs 0,833) sans le dépasser. Cohérent avec D4 (l'attente indue domine les pertes). Mais cela montre aussi que ce « gain » est du calcul de l'exécuteur : le réseau + règle ≈ glouton, pas mieux. La recherche sans réseau à 84 évaluations (0,675–0,700 sur VAL_CAL) est elle-même au niveau du glouton, la cible 0,70 est donc le plafond de ces contrôles à ce budget (B300 : 0,825 de référence). Le plafond dur de 84 est respecté (max 82) ; le SearchAgent d'origine dépasse (max 97 à B84, 107 à B100). Les « évaluations » de POLICY/NOIDLE sont des passes avant, non comparables.

## Séparation appris/calculé (ce qui est établi à ce stade)
Ce qui est appris : le classement des actions légales (étape 0 : au niveau de l'ordre par défaut calculé, sous le glouton au top-1). Ce qui est calculé : légalité, exécution, recherche, règle NOIDLE. Non mesurés faute d'évaluation de NET (arrêt) : part des décisions dont le candidat final vient du réseau, remplacement par un classement aléatoire dans la recherche, coût passes/évaluations/CPU de NET. Le code de ces mesures est livré et testé (diagnostics du `GuidedSearchAgent` : plans différents du défaut, accord avec l'argmax, CPU réseau/recherche) mais n'a pas été exécuté sur NET.

## Réponse aux questions
- Le réseau améliore-t-il la recherche à évaluations égales ? **Non démontré** (non évalué par la règle d'arrêt). Indice défavorable : son classement n'est pas meilleur que l'ordre par défaut codé à la main ni que celui du glouton sur 4 006 états de grandes instances.
- Justifie-t-il de reprendre les MVP 3 à 7 sur cette base ? **Non, pas sur ces données.** Ce qui est établi est que (a) l'imitation brute échoue surtout par attente indue, récupérable par une règle calculée qui amène le réseau au niveau du glouton ; (b) une recherche à 84 évaluations sans réseau est au niveau du glouton. Rien ne montre une valeur ajoutée apprise au-delà de ces contrôles. Une reprise devrait d'abord montrer, avec un pré-enregistrement neuf, un classement qui bat l'ordre par défaut en top-1 (> 0,982 glouton) ou, mieux, qui change le résultat d'une recherche à budget égal.

## Limites
Étape 0 sur 3 graines de modèle, états de survivants/prouvables, couverture saturée (métrique peu discriminante à K ≥ 2) ; le dispositif planifié (ordre statique par plan, une passe avant par replanification) ne laisse de toute façon au réseau qu'un levier limité (priorité de démarrage) ; le critère d'arrêt a été écrit avant la mesure mais son second terme s'est avéré très sévère ici (aléatoire presque saturé) : on pourrait le juger mal calibré, et le rapport le dit ; il n'a pas été assoupli. Pas de TEST. Variance : sd entre modèles 0,066–0,098 (VAL_CAL), à comparer à ±0,075 binomial pour 40 instances. Pas d'entraînement (§7 du pré-enregistrement : conditionné à une étape 0 réussie).

## Reproduction
`mvn -o compile` ; `experiments/cogloop/guide/run.sh CoverageMain 1 3 100000` puis `python3 -I experiments/cogloop/guide/analyze_step0.py` ; `experiments/cogloop/guide/run.sh GuideMain VAL_CAL GREEDY,B84ORIG,B100,DEFAULT,GREEDY_PRIORITY,POLICY,NOIDLE 1 10 ctrl_VAL_CAL.csv` (idem VAL_ID) puis `python3 -I experiments/cogloop/guide/analyze_ctrl.py`. Pour NET (non exécuté) : `GuideMain VAL_CAL NET,RANDOM,NET_PRUNE3 1 3 ...`. Tests : `mvn -o test -Dtest='fr.rcrn.cogloop.**.*Test'`.
