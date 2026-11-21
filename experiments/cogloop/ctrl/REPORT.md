# MVP 2 — contrôleur récurrent appris et mises à jour du contexte (`fr.rcrn.cogloop.bridge`, `fr.rcrn.cogloop.ctrl`)

Branche `cog-ctrl` (worktree `/home/eric/git/deepnet-cog-ctrl`). Protocole : `PREREGISTRATION.md` (commité avant tout entraînement ; amendement 1 = bug d'étiquetage corrigé avant toute évaluation ;
amendement 2 = robustesse du harnais à la limite de ressources). Résultats agrégés : `results/summary.md` (généré par `tools/summarize.py`), CSV bruts `results/ctrl_*_s1-5.csv` et `_s6-10.csv`, journaux
d'entraînement `results/train_*.log`, poids `models/`. 10 graines (extension déclenchée : 5 graines = 45 min d'entraînement < 4 h). Rien n'est poussé. CEST-15 inchangé. Aucune classe existante hors `cogloop` modifiée.

## Verdict

**Résultat NÉGATIF.** Le contrôleur appris (bras FULL) réussit **21,6 %** des épisodes de TEST (10 graines, écart-type 0,059, min–max 0,13–0,34) contre **65 %** pour le glouton, **69 %** pour la recherche à ≈ 84 évaluations
(B100) et **80 %** pour B300. Plus haut échelon pré-enregistré atteint : **aucun** (A1 « ≥ 0,30 » elle-même n'est pas tenue). Le MVP 2 n'est PAS validé ; le contrôleur ne gagne PAS sa place face à la recherche à budget comparable.
Sur VAL_ID (même taille que l'entraînement) il atteint 70 % (glouton 83 %, B300 88 %) : même dans la distribution il ne bat pas les contrôles.

Critères (TEST, voir `results/summary.md`) : A1 NON TENUE (0,216) ; A2 NON ; A3 NON (et budget non comparable : 173 passages vs 84 évaluations) ; A4 NON (budget comparable : 173 ≤ 1,25 × 219) ; A5 NON (succès sans rejet / succès = 0,10) ;
A6 NON (0,209 contre 0,581) ; A7 « tient » trivialement (plancher : FORME 0,17 vs TAILLE 0,27) ; B1 NON (voir ci-dessous) ; B2 tient (stabilité 0,81) ; B3 tient (0 fait perdu ; ALREADY_DONE 0,0007/décision après changement de but) ;
C1 NON TENUE à la lettre (NO_GOAL 0,091 ≤ 0,216 − 0,15 = 0,066 est faux ; écart −0,125, mais NO_GOAL < FULL sur la quasi-totalité des graines) ; C2 NON TENUE (FULL − NO_GATE = −0,005) comme prédit ; D tient (87 tests verts, 0 incohérence exécuteur/vérificateur).

## Résultats

Succès, moyenne ± écart-type [min–max] sur 10 graines (contrôles : une exécution, Wilson 95 %) :

| jeu | FULL | NO_GOAL | NO_GATE | GREEDY | SEARCH_B100 | SEARCH_B300 | B1000 |
|---|---|---|---|---|---|---|---|
| VAL_ID (60) | 0,698 ± 0,062 [0,60–0,80] | 0,497 ± 0,049 | 0,703 ± 0,053 | 0,833 | 0,850 | 0,883 | 0,883 |
| VAL_CAL (40) | 0,390 ± 0,084 [0,28–0,55] | 0,195 ± 0,096 | 0,388 ± 0,094 | 0,700 | 0,600 | 0,825 | 0,850 |
| TEST (100) | 0,216 ± 0,059 [0,13–0,34] | 0,091 ± 0,041 [0,01–0,15] | 0,221 ± 0,073 [0,10–0,34] | 0,650 [0,55–0,74] | 0,690 | 0,800 | 0,890 |

Autres métriques TEST (FULL) : succès sans aucun rejet 2,1 % ; rejets 11,2/épisode ; passages avant 173,5/épisode (NO_GATE 125, NO_GOAL 207) ; succès | interruption 0,209 (glouton 0,581 ; B300 0,743) ; succès | changement de but 0,207 ;
TAILLE 0,27 / FORME 0,17. Variance entre graines : 0,06–0,07 (≈ ±0,06 d'écart-type) — large devant l'écart FULL/NO_GATE (−0,005, donc indiscernables). Statuts : échecs par ÉCHÉANCE dépassée (FAILED), jamais STUCK ni limite de ressources.
Aucun intervalle de Wilson poolé ne rapproche FULL des contrôles (écart ≥ 40 points).

**Équivalence de budget.** 1 passage avant = 1 évaluation (nominal) : FULL consomme 173 passages (TEST) contre 84 (B100) et 219 (B300) évaluations : comparable à B300 (≤ 1,25×), non comparable à B100. En temps CPU l'équivalence est
fausse d'un facteur ≈ 10³ : réseau 430–720 ms/épisode (autodiff maison, un graphe par pas) contre 0,4–1 ms pour B100/B300 (`results/ctrl_cpu_s*.csv`, 40 épisodes TEST, 1 fil). Même à budget nominal, le contrôleur perd.

**(b) Changement de but** (paires contrefactuelles appariées, TEST, 612 paires « exigeantes », 1 430 de contrôle ; but modifié par un GOAL_CHANGE synthétique injecté dans le flux, même historique, solveur en ligne comme référence) :
FULL : l'action change dans 51 % des paires exigeantes (DROP 25 %, ADD 71 %), les deux actions sont celles du solveur dans 33 % ; NO_GOAL : 32 % / 4 % ; NO_GATE : 53 % / 37 %. B1 (≥ 0,70 ; ≥ 0,50 ; écart ≥ 0,25) : seul l'écart FULL − NO_GOAL (+0,29) tient → B1 NON TENUE.
Le vecteur d'objectif est donc utilisé (NO_GOAL ne peut pas suivre le nouveau but : 4 % de bonnes paires) mais le contrôleur ne suit pas un retrait de but (DROP : 25 %) : il continue le travail devenu inutile. Stabilité sur paires de contrôle : 81 % (B2 tient).
Rétention : 0 fait perdu dans tous les épisodes TEST et tous les bras (garantie du pont, testée) ; les relances de tâches déjà terminées restent rarissimes (0,07 % des décisions après changement) : la connaissance valide survit, c'est la POLITIQUE qui est mauvaise, pas la mémoire.

**(c) Ablations.** NO_GOAL : −12,5 points au TEST (−20 VAL_ID) : le vecteur d'objectif gagne une place réelle mais C1 (−15) n'est pas atteint. NO_GATE ≈ FULL partout (−0,005 TEST ; VAL_ID +0,005) : **le gate appris ne gagne pas sa place**, ce que le pré-enregistrement prédisait
(l'état est markovien via le flux). Diagnostic : 6 071 mises à jour de contexte consignées (FULL, TEST), valeurs du gate non saturées ; sans effet mesurable sur le succès.

**(d) Appris / calculé.** Appris : routage start/abort/wait (SkillActivationNetwork), pointeurs sur tâches et modes, propagation sur le graphe des prérequis, gate, tête d'hypothèse. Calculé en Java (aucune stratégie) : pont événements → faits, reconstruction de la vue depuis les faits, masque bien formé + mémoire des rejets,
limites (ContextStack, Limits de CognitiveState), vérification des hypothèses par faits observés. L'exécuteur exact et le solveur ne servent qu'à (i) vérifier a posteriori, (ii) étiqueter l'ENTRAÎNEMENT. Garanti par test (`CtrlSeparationTest`) : pas d'import exécuteur/solveur/légalité dans les classes d'inférence ; wrapper `Blind` ;
aucune caractéristique « prêt/nécessaire/chemin critique ». Hypothèse « START serait accepté » : exactitude 87 % (VERIFIED/(VERIFIED+REFUTED), FULL), mais elle ne rebranche pas sur la décision.

## Ce qui a échoué (honnête)
- **Piétinement start/abort** : FULL abandonne ≈ 27 tâches par épisode de TEST (40 500 abandons sur 1 000 épisodes pour FULL contre 14–38 pour glouton/B300) : le réseau démarre puis abandonne, perd du temps et dépasse l'échéance. 11 rejets/épisode. Les rejets de PREREQ/CAPACITY surviennent parce que le masque n'encode volontairement pas la légalité.
- **Généralisation d'échelle** : 70 % à la taille d'entraînement (VAL_ID), 39 % à 14–19 tâches (VAL_CAL), 22 % au TEST (18–21) malgré 300 variantes de tailles 8–12 : K = 8 tours de messages appris sur chaînes ≤ 12 ne propagent pas fiablement « nécessaire » sur des profondeurs plus grandes (non diagnostiqué plus finement : pas de mesure d'exactitude par profondeur).
- Précision d'imitation à l'entraînement 94 % par pas (acc_pas) mais l'erreur se compose sur des épisodes de 60–100 pas ; le correctif DAgger (2 tours × 120 épisodes de politique) n'a pas comblé l'écart ; la politique en exécution libre dérive hors distribution.
- Opérations internes read/propose/update non sélectionnées discrètement (pas d'étiquettes) ; `terminate` sans objet. Le gate est une mise à jour latente, pas un choix discret supervisé.
- Bug d'étiquetage (amendement 1) et limite de faits (amendement 2) découverts en cours de route, corrigés sans toucher aux seuils.

## Limites
Un domaine ; 10 graines ; hyperparamètres gelés a priori (aucune recherche : un échec d'optimisation n'est pas exclu comme cause, par ex. capacité d=32, K=8, 30 époques) ; étiquettes d'un solveur en ligne tronqué à 20 000 évaluations ; paires contrefactuelles synthétiques issues de trajectoires de l'expert ;
temps CPU du réseau non optimisé (autodiff générique) ; équivalence de budget nominale ; A7 non informatif à un niveau plancher ; jeux VAL jamais utilisés pour sélectionner (instantané final). Le premier lancement d'évaluation a été interrompu par la limite de ressources (amendement 2) : aucune donnée n'en est retenue.

## API du contrôleur (pour MVP 3 sous-objectifs et MVP 5 compétition de propositions)
- `EventBridge(Statement[, Limits])` : `feed(Observation | (time, events))`, `state()` (CognitiveState), `goalTasks(state)` ; `StateReader.view(state, time)` → `StateView` ; `EventCodec` (événement ↔ proposition).
- `StepBuilder(statement, useGoal)` : `build(obsAveugle)` → `Step` (nœuds, global, relations, masque) ; `record(action)` ; `encode/decode` (logits ↔ Action).
- `CtrlNet(arm, seed, d, hidden, rounds, slots)` : `forward(Step, Rec)` → `Out{logits (masqués), hypo (n×2), next (s, mem), gates}` ; `stepLoss` ; `registry` (SkillRegistry de 7 opérations) ; poids via `Trainer.save/load`.
  Points d'extension : (MVP 3) remplacer le but unique `goalVec` par une pile de sous-buts (`CognitiveState.interrupt/resume` est déjà alimenté par le pont ; `ContextStack` borne la profondeur) ; la tête `hypo` et `CognitiveState.propose/verify` fournissent le canal de propositions à mettre en compétition (MVP 5) : une proposition = (tâche, mode) + confiance σ(hypo), vérifiable par les faits observés.
- `CtrlAgent(net, name)` : `Agent` (argmax, 1 passage/décision, `evaluations()` = passages, `diagnostics()` : mises à jour de contexte, hypothèses, gate, faits perdus) ; `Blind.wrap(agent)` obligatoire en évaluation ; `Collector` (experts/DAgger) et `Teacher` : ENTRAÎNEMENT seulement.
- Conclusion d'architecture : tant que la politique ne bat pas un glouton, brancher des sous-buts ou une compétition de propositions sur ce contrôleur n'a pas de base ; un MVP 3 devrait d'abord traiter le piétinement et la généralisation en profondeur (par exemple en entraînant sur des profondeurs ≥ test, ou en exposant la tête d'hypothèse à la décision).

## Reproduction
Voir `PREREGISTRATION.md` §9 ; graines 6–10 : `... CtrlMain train ALL 6 10` puis `eval`/`analyze ALL 6 10` (depuis la racine du worktree : les chemins sont relatifs). Résumé : `python3 experiments/cogloop/ctrl/tools/summarize.py`.
Tests : `mvn -o test -Dtest='fr.rcrn.cogloop.**.*Test'` → 87 verts (pont 8, réseau 6 dont gradients par différences finies sur tous les paramètres des 3 bras, séparation 9, entraînement 3 déterministe, + MVP 0/1).
