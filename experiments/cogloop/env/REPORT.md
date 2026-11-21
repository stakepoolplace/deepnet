# Rapport — MVP 0 « contrat et contrôles » (`fr.rcrn.cogloop.env`)

Branche `cog-env` (worktree `/home/eric/git/deepnet-cog-env`). Pré-enregistrement : `PREREGISTRATION.md` (commité avant toute évaluation ; amendements 1 et 2 commités avant l'évaluation
des bras LLM sur validation-calibration et test). Rien n'est poussé. Aucune classe existante hors `fr.rcrn.cogloop` n'est modifiée. CEST-15 inchangé.

## 1. Livré
- Domaine (tâches, prérequis, ressources renouvelables et stocks consommables/produits, pannes, annulations, retards, changements d'objectif et d'échéance), événements en rendu structuré
  ET en 5 paraphrases françaises par type (3 d'entraînement, 2 inédites), actions `START/ABORT/WAIT`, exécuteur exact (`ExecState`), vérificateur indépendant (`Verifier`), solveur exact
  (`ExactSolver` : oracle rétrospectif et planificateur en ligne à budget borné), générateurs déterministes, jeux disjoints par signature (`Datasets`), contrôles (a)–(e),
  mémoire textuelle non-LLM (`TextMemory`), métriques (Wilson, variance par graine et par bloc).
- 35 tests JUnit déterministes, verts (`mvn -o test -Dtest='fr.rcrn.cogloop.**.*Test'`) : règles de l'exécuteur calculées à la main ; exécuteur = recalcul indépendant sur 100+ épisodes (dont un agent
  « chaotique » qui force des rejets) ; solveur = force brute sur l'espace d'actions COMPLET ; plans de l'oracle rejouables ; disjonction (signatures, noms, tailles, formes) ; déterminisme ;
  non-fuite ; rendu/extraction/suivi d'état par le flux ; client Ollama contre un serveur simulé.
- NON EXÉCUTÉS (déclarés) : `gemma4:e4b` (retiré à la demande de l'utilisateur : trop lourd pour la machine) ; petit Transformer du dépôt (infrastructure `LocalFormat`/`LocalTransformerClient`/`LocalTrainer`
  écrite et compilée, jamais entraînée ni évaluée) ; tout LLM externe (`HttpLlmClient` n'est créé que si `COGLOOP_LLM_ENDPOINT` est défini).

## 2. Calibration (validation uniquement ; `results/calibration.csv`)
Grille taille {8…18} × marge {0,05…0,8}, 40 instances/taille. Succès RANDOM_VALID / RANDOM_FOCUSED / GREEDY / SEARCH_B300 :

| taille | marge 0,05 | 0,1 | 0,2 | 0,4 | 0,8 |
|---|---|---|---|---|---|
| 8 | .00/.10/.80/.90 | .00/.16/.90/.93 | .00/.30/.95/.95 | .00/.59/.98/.98 | .00/.92/.98/.98 |
| 12 | .00/.01/.73/.83 | .00/.05/.75/.90 | .00/.13/.85/.95 | .00/.46/.95/.98 | .00/.87/.98/.98 |
| 16 | .00/.02/.65/.80 | .00/.05/.68/.83 | .00/.12/.90/.85 | .00/.45/.95/.95 | .02/.85/.98/.95 |
| 18 | .01/.03/.70/.83 | .01/.06/.78/.85 | .01/.10/.85/.90 | .02/.45/.93/.90 | .02/.88/.93/.93 |

Règle pré-enregistrée → **taille 18, marge 0,05, niveau 1**. Honnêteté : niveau 1 atteint de justesse (RANDOM_FOCUSED = 3 %) ; les contrôles non triviaux sont à 70–83 %, le domaine n'est « difficile »
qu'avec une échéance quasi égale à l'optimum rétrospectif (la marge la plus serrée de la grille). RANDOM_VALID est au plancher (≈ 0 %) dans toute la grille dès 8 tâches : rapporté, ne conditionne pas le choix (prévu).

## 3. Jeux (`results/datasets_manifest.csv`)
TRAIN 200 (4–7 tâches nécessaires, 6–9 au total) ; VAL_ID 60 (+INTREE) ; VAL_CAL 40 (14–19 nécessaires, 19–26 au total) ; TEST 100 (18–21 nécessaires, 24–28 au total ; 50 « TAILLE » : formes connues
plus grandes ; 50 « FORME » : LATTICE 30, SKIP 20, jamais vues). Signatures disjointes entre les 4 jeux (assertion à la construction + test), réservoirs de noms disjoints, test > entraînement.
Écart : la taille nominale 18 de VAL_CAL donne 14–19 tâches nécessaires (les générateurs ajustent le nombre de noeuds) ; le test est un peu plus grand que la cellule calibrée (limite).

## 4. Contrôles (a)–(c) (`results/controls_summary.csv`, `controls_runs.csv`)
Succès (Wilson 95 % sur les épisodes ; RANDOM_* : 5 graines d'agent par instance).

| bras | VAL_ID (n=60) | VAL_CAL (n=40) | TEST (n=100) | TEST TAILLE | TEST FORME |
|---|---|---|---|---|---|
| RANDOM_VALID | 0,0 % [0,0–1,3] | 0,5 % [0,1–2,8] | 0,0 % (0/500) [0,0–0,8] | 0/250 | 0/250 |
| RANDOM_FOCUSED | 13,7 % [10,2–18,0] | 3,0 % [1,4–6,4] | 0,4 % (2/500) [0,1–1,4] | 0,4 % | 0,4 % |
| GREEDY_LOCAL | 83,3 % [72,0–90,7] | 70,0 % [54,6–81,9] | 65,0 % [55,3–73,6] | 66 % [52–78] | 64 % [50–76] |
| SEARCH_B100 | 85,0 % | 60,0 % [44,6–73,7] | 69,0 % [59,4–77,2] | 70 % | 68 % |
| SEARCH_B300 | 88,3 % | 82,5 % [68,1–91,3] | 80,0 % [71,1–86,7] | 84 % [71–92] | 76 % [63–86] |
| SEARCH_B1000 | 88,3 % | 85,0 % [70,9–92,9] | 89,0 % [81,4–93,7] | 90 % | 88 % |
| SEARCH_B5000 | 88,3 % | 90,0 % [77,0–96,0] | 94,0 % [87,5–97,2] | 94 % | 94 % |
| SEARCH_B300000 (plafond en ligne) | 88,3 % | 97,5 % [87,1–99,6] | 97,0 % [91,6–99,0] | 94 % | 100 % [92,9–100] |

Coût (TEST) : ≈ 19–20 actions START+ABORT pour tous les agents non aléatoires ; évaluations moyennes SEARCH 84 / 219 / 553 / 1635 / 8991 (budgets 100 / 300 / 1000 / 5000 / 300000 ; budget = borne dure à une expansion près).
Temps de fin / T* sur les succès : 1,00–1,03. Rejets : 0 pour GREEDY et le hasard valide ; SEARCH_B100 : 0,04 action rejetée par épisode au test (plan périmé après un événement quand le budget interdit de replanifier).
Variance : entre graines d'agent (RANDOM_FOCUSED) 0,5–5 points ; entre blocs de 20 instances 0,03–0,28 (GREEDY test 0,10 ; B5000 0,04).

### Hypothèses du pré-enregistrement
- H1 exécuteur : CONFIRMÉE (0 divergence ; plans de l'oracle rejoués à l'identique ; force brute = solveur sur toutes les petites instances testées ; 0 incohérence sur les 180 épisodes LLM vérifiés).
- H2 non-fuite : CONFIRMÉE (tests). Limite assumée : l'échéance ≈ 1,05·T* est une information indirecte.
- H3 SEARCH_B5000 ≥ SEARCH_B300 ≥ GREEDY ≥ RANDOM_FOCUSED : CONFIRMÉE (VAL_CAL 90/82,5/70/3 ; TEST 94/80/65/0,4). B100 (69 %) dépasse GREEDY (65 %) au test sans séparation des intervalles.
- H4 le budget compte (B100 < B1000, Wilson disjoints) : NON CONFIRMÉE sur VAL_CAL (chevauchement) ; CONFIRMÉE sur TEST (n=100).
- H5 interruptions : taux avec interruption < taux sans événement pour tous les contrôles non aléatoires au test (B300 : 74 % vs 100 %), mais la strate « sans événement » n'a que 8 instances : indicatif.
  « l'écart de SEARCH est inférieur à celui de GREEDY » : RÉFUTÉE au test (B300 : −26 points ; GREEDY : −17 points ; n=8).
- H6 transfert TAILLE/FORME : CONFIRMÉE (aucun écart hors Wilson ; GREEDY 66 % vs 64 %, B300 84 % vs 76 %).
- Calibration de niveau 1 : critère de validité du MVP 0 satisfait.
Non-plafonnement au test : GREEDY (65 %) et SEARCH_B100–B5000 (69–94 %) ne plafonnent pas ; SEARCH_B300000 (97 %) est proche du plafond ; RANDOM_VALID (0/500) et RANDOM_FOCUSED (2/500) sont au plancher
(le hasard ne peut pas être non plancher à cette taille : déclaré dès la calibration).

## 5. Interprétation sobre
La recherche exacte à 300 évaluations bat déjà le glouton et 5000 évaluations donnent 94 % : un mécanisme futur ne vaut que s'il bat SEARCH_B300 à coût égal (≈ 220 évaluations/épisode) ou approche
SEARCH_B5000 pour moins. Le plafond en ligne (97 %) borne à ≈ 3 points la marge au-dessus des contrôles ; des sous-ensembles plus durs (interruptions multiples, marge nulle) restent à définir pour une étape suivante,
sans toucher aux seuils pré-enregistrés. Ce domaine d'ordonnancement ne dit rien d'autres domaines ; l'oracle est rétrospectif.

## 6. Bras LLM (d) et (e) — « qwen2.5:3b local (3 B, Q4) » via Ollama (aucune généralisation à d'autres LLM)
Protocole (amendements 1 et 2) : température 0, graine 42, `think=false`, `num_ctx` 16384, sortie contrainte par schéma JSON (verbe ∈ {START, ABORT, WAIT}, tâche ∈ identifiants de l'énoncé, mode entier borné ;
aucune vérification de légalité), 1 graine, plafond de 250 appels/épisode, journal intégral `llm_logs/prompts_*.jsonl`. (d) énoncé + 12 dernières lignes d'événements ; (e) plan textuel fabriqué par le modèle une
seule fois + mémoire extraite du journal par motifs. Effectifs (amendement 2, fixés pour le débit) : VAL_ID 30, VAL_CAL 20, TEST 40 (20 TAILLE + 20 FORME). 5+5 épisodes de développement (graine 9) ont précédé.

| bras | VAL_ID (n=30) | VAL_CAL (n=20) | TEST (n=40) | TEST TAILLE (20) | TEST FORME (20) |
|---|---|---|---|---|---|
| (d) LLM seul | 0/30 [0–11,4 %] | 0/20 [0–16,1 %] | 0/40 [0–8,8 %] | 0/20 [0–16,1 %] | 0/20 [0–16,1 %] |
| (e) LLM mémoire + plan | 0/30 [0–11,4 %] | 0/20 [0–16,1 %] | 0/40 [0–8,8 %] | 0/20 | 0/20 |

**0 succès sur 90 épisodes par bras (0/90 : Wilson [0 ; 4,1 %])** ; aucun épisode exclu (les 11 épisodes VAL_ID du bras (d) exécutés au-delà de 30 sont journalisés mais exclus des agrégats, comme prévu).
À comparer à GREEDY_LOCAL 65–83 %, SEARCH_B300 80–88 %. H7 (les bras LLM n'atteignent pas GREEDY) : CONFIRMÉE ; H8 ((e) ≥ (d)) : indéterminée (0 = 0 en succès) ; H9 (rejets non nuls) : CONFIRMÉE.

Coût mesuré (90 épisodes/bras) : (d) 4 698 appels, 6,41 M jetons de prompt, 64 k jetons de sortie, 6 205 s (≈ 69 s/épisode) ; (e) 2 008 appels, 2,47 M jetons de prompt, 63 k jetons de sortie, 4 582 s (≈ 51 s/épisode).
Moyennes par épisode au test : (d) 49 appels, 80 k jetons de prompt, 78 s ; (e) 22 appels, 33 k jetons de prompt, 64 s. Les deux bras tournaient en parallèle sur un GPU saturé (temps par appel × 2–3 par rapport aux essais de développement).
Les contrôles non-LLM coûtent ≈ 0 à 9 000 évaluations d'exécuteur par épisode, soit des millisecondes.

Échecs de format et cas limites (honnêtes) :
- Erreurs de format : 0 (la sortie contrainte par schéma garantit un JSON bien formé) ; la contrainte ne garantit pas la légalité : l'hallucination d'actions apparaît entièrement sous forme de REJETS de l'exécuteur.
- Rejets par épisode au test : (d) 38,8 ; (e) 21,0. Motifs (TEST, (d)) : PREREQ_MISSING 1 126, ALREADY_DONE 204, ALREADY_RUNNING 163, NOT_RUNNING 33, STOCK 15, VOIDED 9 ; ((e)) : PREREQ_MISSING 715, ALREADY_RUNNING 126.
  Le modèle lance des tâches dont les prérequis ne sont pas terminés (c'est l'erreur dominante), ou relance des tâches déjà terminées/en cours (perte de suivi de l'état).
- Boucles : à température 0 et prompt quasi identique, le modèle répète l'action refusée ; STUCK (> 20 rejets consécutifs, règle du protocole : échec) = 34/40 pour (d) et 40/40 pour (e) au test (les autres (d) vont jusqu'à l'échéance : FAILED).
  Pour (e), l'épisode se termine toujours à 21–24 appels : la boucle commence dès le premier ordre.
- Plan textuel (e) : plan vide dans 29/40 épisodes de test (8/20 VAL_CAL, 7/30 VAL_ID) ; non vide, il est court (≈ 2,7 tâches en moyenne au test, 8 sur VAL_CAL) pour ≥ 18 tâches nécessaires : le modèle ne produit pas de plan complet et le suivi de plan ne se met jamais en place.
- Perte d'objectif après interruption : non mesurable de façon informative (taux de succès nul partout, y compris sans interruption : 0/4 au test, 0/18 en VAL_ID) ; l'échec précède les interruptions.
- Sensibilité au libellé : signalée par l'utilisateur sur un test de fumée (« wait » puis « start » quand on ajoute « et rien ne la bloque ») ; NON testée ici (un seul libellé de prompt par bras, fixé d'avance) ; l'échec massif sur les prérequis est cohérent avec cette sensibilité mais n'en est pas une mesure.
- Limites : prompts non optimisés (un seul gabarit) ; une graine ; effectifs réduits (amendement 2) ; fenêtre de contexte (d) de 12 lignes ; un résultat de 0 % est borné par Wilson [0 ; 4,1 %] sur 90 épisodes mais ne dit rien d'un autre gabarit de prompt ni d'un autre modèle.

## 7. Limites (en plus de celles du pré-enregistrement §8)
Strates « sans événement » trop petites (8 au test) ; VAL_CAL légèrement plus petite que le test ; le STUCK (> 20 rejets consécutifs) pénalise les agents déterministes qui bouclent ; contrôles (b)/(c) lisent la fermeture de
l'objectif et l'état exact (ce sont des contrôles, pas des modèles à apprendre) ; SEARCH_B100 se dégrade par péremption du plan ; l'oracle n'a pas d'ABORT volontaire d'une tâche utile (validé contre force brute en petite taille seulement) ;
temps CPU des contrôles non mesuré (évaluations seulement) ; seul un LLM de 3 B, un gabarit, une graine.

## 8. API pour la suite
`Agent { String name(); void begin(Statement, long seed); Action act(Observation); long evaluations(); Map<String,Object> diagnostics(); }` ; une action par appel : `START(tâche,mode)`/`ABORT(tâche)` laissent le temps inchangé,
`WAIT` avance d'un tick ; action rejetée = aucun effet + événement `ACTION_REJECTED`. `Observation` : `time`, `newTick`, `events` (List<Event>), `state()` (StateView exact), `legalActions()`, `structuredLines()`, `textLines()`.
`Event` : `time`, `type` (RESOURCE_DOWN/UP, TASK_CANCELLED/DELAYED/STARTED/COMPLETED/ABORTED, GOAL_CHANGE, ACTION_REJECTED) + champs. `Statement` = énoncé agent (ressources, stocks, tâches, objectif, échéance). `StateTracker` reconstruit
l'état depuis (Statement + flux) ; `TextMemory` depuis le texte (motifs). Jeux : `Datasets.train/validationId/validationCal/test`, `EvalMain.buildSets(n, marge)`, `Instance{id, split, family, scenario, signature, nNeeded, optimum…}`,
`Generator.withSlack`. Exécution : `Episode.run(scenario, id, agent, seed, paraphrases, renderSeed)` → `EpisodeResult` ; `Evaluation.run/aggregate` ; `Verifier.verify` ; `ExactSolver.solveHindsight/solveOnline`.
LLM : `LlmClient{name, complete(Prompt)}`, `OllamaLlmClient`, `HttpLlmClient`, `DryRunClient`, `LlmAgent`, `PromptBuilder/PromptSerializer`.

## 9. Reproduction
```
cd /home/eric/git/deepnet-cog-env
mvn -o test -Dtest='fr.rcrn.cogloop.**.*Test'
mkdir -p /tmp/cogrun && cp -r target/classes /tmp/cogrun/classes ; CP="/tmp/cogrun/classes:$(cat /home/eric/.claude/jobs/9cba98b1/tmp/cp.txt)"
flock -w 43200 /tmp/deepnet-heavy.lock java -Xmx6g -cp "$CP" fr.rcrn.cogloop.env.eval.EvalMain calibrate   # results/calibration.csv, chosen.properties
flock -w 43200 /tmp/deepnet-heavy.lock java -Xmx6g -cp "$CP" fr.rcrn.cogloop.env.eval.EvalMain evaluate    # results/controls_*.csv, datasets_manifest.csv
# bras LLM (Ollama + qwen2.5:3b requis) :
java -Xmx2g -cp "$CP" fr.rcrn.cogloop.env.eval.LlmEvalMain timing
for s in "VAL_ID 30" "VAL_CAL 20" "TEST 40"; do java -Xmx2g -cp "$CP" fr.rcrn.cogloop.env.eval.LlmEvalMain run $s de; done   # (d) et (e) ; reprise automatique
java -cp "$CP" fr.rcrn.cogloop.env.eval.LlmSummary                                                         # results/llm_summary.csv
```
