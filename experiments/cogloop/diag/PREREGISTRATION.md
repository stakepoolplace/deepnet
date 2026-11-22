# PROTOCOLE DE DIAGNOSTIC du contrôleur (post-MVP 2/2b) — pré-enregistrement

Branche `cog-diag` (worktree `/home/eric/git/deepnet-cog-diag`), sous-paquet `fr.rcrn.cogloop.diag`, sorties `experiments/cogloop/diag/`.
Ce protocole est DISTINCT du cycle MVP 2/2b : il ne requalifie aucun de ses verdicts (négatifs) ; il cherche les CAUSES. Aucune classe existante n'est modifiée ;
tout est ajouté par composition/extension. CEST-15 inchangé. Rien n'est poussé. Ce fichier est commité AVANT toute mesure ; tout écart ultérieur est consigné
dans « Amendements » (commité avant la mesure concernée). Aucun seuil ci-dessous n'est modifié après observation.

## 0. Matériel et conventions communes
- Modèles déjà entraînés, en LECTURE : `ctrl/models/` (MVP 2 : FULL_s1..10, NO_GATE_s*, NO_GOAL_s*) et `ctrl/models_2b/` (MVP 2b), 10 graines. Config MVP 2 = `Trainer.Config()` ; 2b = `Trainer.Config.v2b()`.
- Jeux : VAL_ID (60 instances, 4–7 tâches nécessaires, `EvalMain.buildSets(18, 0.05)`) et VAL_CAL (40, 14–19). Le jeu TEST n'est utilisé NULLE PART dans ce protocole.
- Valeur exacte d'un état = `ExactSolver.solveOnline(ExecState.fromView(...), budget)` : plus petit temps de fin ≤ échéance, FUTUR INCONNU (comme l'étiqueteur). `found=false` ⇒ but infaisable dans l'échéance
  (à connaissance courante). Budget de preuve des diagnostics : 2 000 000 évaluations ; une résolution tronquée (`truncated`) n'est JAMAIS classée : comptée à part et rapportée.
- Budget d'étiquetage de l'ENTRAÎNEMENT (référence pour « cible de Teacher ») : 20 000 évaluations (`Trainer.Config.labelBudget`), via `Teacher.labelOf`.
- États dédoublonnés par (instance, `ExecState.key()`) ; états visités = ceux d'épisodes en exécution libre (a) de l'expert (solveur en ligne qui agit, comme `Collector.expert`) et (b) de la politique FULL 2b (graines 1–10) ; D2 ajoute (c) FULL MVP 2.
- « Faisable » = le solveur en ligne trouve un plan depuis l'état. Les états non faisables sont comptés mais exclus des ratios D1 (toute action y est destructrice, non informatif).
- Action candidate bien formée : START(i,m) avec mode m existant, ABORT(i) si i en cours, WAIT. « Légale » : l'exécuteur l'accepterait (`startRejection==null`, tâche en cours, pas de surcharge pour WAIT).

## D1. Audit des cibles (instances VAL_ID, nNeeded ≤ 6 ; 3 fils)
Pour chaque état faisable et chaque action LÉGALE a : valeur T(a) = solveOnline(état après a) (a appliquée sur copie ; WAIT avance d'un tick). V* = min_a T(a) (comparée à solveOnline(état) : écart rapporté).
Classes (T prouvé seulement) : **EQ** T(a)=V* ; **TOL** V*<T(a)≤échéance (dégrade l'optimum mais préserve le succès) ; **DESTR** infaisable après a. Illégales : classe ILLEGAL (négatif correct).
Étiquetée = `Teacher.labelOf(...).target[a] > 0`.
Mesures : (m1) part des actions légales NON étiquetées qui sont EQ (resp. EQ∪TOL), par famille (START / ABORT / WAIT) ; (m2) part d'ÉTATS « contaminés » = ≥ 1 action non étiquetée EQ∪TOL ;
(m3) part des cibles issues d'un plan tronqué à 20 000 (`truncated`) et part d'états sans plan (`found=false`, sautés par `Trainer.episodeLoss`), sur états visités par la politique ; (m4) effet de μ (modèles 2b FULL) :
masse de la perte de non-vraisemblance Σ_j −log(1−p_j) sur les actions bien formées de cible nulle, ventilée par classe EQ / TOL / DESTR / ILLEGAL ; (m5) classement du réseau : le top-1 / l'une des 3 meilleures actions LÉGALES du réseau est EQ (sur états visités par la politique, modèles 2b FULL).
**Règle R1** : la modification « cible fondée sur la valeur/le regret » est JUSTIFIÉE si (m2) ≥ 25 % des états faisables OU (m4) masse sur EQ∪TOL ≥ 20 %. Indicateur I_val = max(m2, m4_EQ∪TOL/0,8) normalisé par le seuil : I_val/0,25 (m2) ; (m4)/0,20.

## D2. Qualité réelle de la tête `hypo` (VAL_ID + VAL_CAL ; FULL MVP 2 et FULL 2b, graines 1–10 ; sans solveur)
Sur toutes les START(i,m) candidates (mode existant) de tous les états visités, score = logit `hypo`, vérité = `Step.ready` (exécuteur). Rapporter : prévalence, précision/rappel à seuil 0,5, AUC, Brier, ECE (10 bins),
part des top-1 par état (meilleur score hypo) qui seraient rejetés ; et sur les décisions START de la politique : taux d'acceptation du START choisi (le « 87 % »), le START choisi est-il le top-1 hypo.
**Règle R2** : hypo est « un classeur de légalité fiable » si AUC ≥ 0,90 ET précision du top-1 ≥ 0,90 ; « non fiable » si AUC < 0,80 OU précision top-1 < 0,75. Supervision de légalité sur les pas sans plan (M_leg) : JUSTIFIÉE si hypo « non fiable » ET (m3) part d'états sans plan ≥ 10 %.
Indicateur I_leg = (m3 états sans plan)/0,10, valable seulement si hypo n'est pas « fiable ».

## D3. Distracteurs à problème utile constant (VAL_ID + VAL_CAL ; 2b FULL graines 1–10 et 2b NO_GATE graines 1–5)
Ajout de k ∈ {0, 4, 8, 16, 32} tâches déconnectées (aucun prérequis, aucun successeur, un seul mode de durée 1, demande 0 sur toutes les ressources, ni consommation ni production de stock) ajoutées en FIN de l'énoncé ; le problème utile est inchangé (asserté : optimum du solveur identique, succès du glouton et de la recherche B100 inchangés — témoin).
Lecture A (rejeu forcé, appariée) : on rejoue sur l'instance k la séquence d'actions de la politique à k = 0 ; à chaque pas, comparer à k = 0 : logits des actions utiles (START/ABORT/WAIT sur les tâches d'origine), masse softmax START/ABORT/WAIT, tâche de l'argmax, saturation (part des |h| de sortie de LayerNorm et des activations tanh internes > 0,95 ou des |préactivation| > 2), dérive de la représentation finale h des tâches utiles (distance cosinus moyenne à k = 0).
Lecture B (exécution libre) : succès à k.
**Règle R3** : la cardinalité PERTURBE si, à k = 16, (succès libre baisse d'au moins 10 points absolus par rapport à k = 0, moyenne des graines) OU (la tâche de l'argmax change dans ≥ 20 % des pas rejoués). Alors : I_hier = |1 − masse_utile(k=16)/masse_utile(0)|/0,30 (modification hiérarchique justifiée si ≥ 1) ; I_reinj = (saturation(k=32) − saturation(0))/0,10 (réinjection justifiée si ≥ 1). Si la cardinalité ne perturbe pas (succès < 5 points et changement d'argmax < 10 %), I_hier = I_reinj = 0 : la taille n'est pas une cause.

## D4. Première perte de faisabilité (VAL_ID, nNeeded ≤ 6 ; FULL 2b et FULL MVP 2, graines 1–10)
En exécution libre, à chaque décision : V(s) puis V(s après action choisie) (futur inconnu, sur copie ; WAIT avance d'un tick sans événement) : la perte est ATTRIBUÉE À L'ACTION ssi V(s+a) > V(s) ; elle est « infaisabilité » si s+a est infaisable, sinon « dégradation ».
Première décision avec dégradation (toute), première avec infaisabilité. Cause (exclusive, ordre de priorité) :
1. ILLEGAL (action rejetée) — compte aussi les épisodes STUCK (≥ 20 rejets consécutifs) ; une action rejetée ne change pas l'état donc ne peut pas elle-même perdre la faisabilité (rapporté tel quel) ;
2. ABORT_DESTRUCTEUR (abandon d'une tâche en cours nécessaire : progrès/stock perdus) ;
3. STOCK_GASPILLE (START dont la consommation de stock prive une tâche nécessaire) ou RESSOURCE_BLOQUEE (START d'une tâche non nécessaire qui occupe de la capacité) ;
4. MODE_LENT (START d'une tâche nécessaire dans un mode strictement dominé en durée alors que la ressource n'était pas contrainte) ; 5. ATTENTE_INDUE (WAIT alors qu'un START rendait V(s) meilleur) ; 6. MAUVAISE_PRIORITE (START nécessaire pas dans l'ordre : reste).
Étiquette croisée POST_EVENEMENT : la décision survient ≤ 5 décisions après un événement exogène (GOAL_CHANGE, TASK_CANCELLED, RESOURCE_DOWN, TASK_DELAYED). Les échecs sans aucune perte attribuée aux actions (perte par événement exogène ou limite d'échéance) sont rapportés sous AUCUNE_PERTE_ATTRIBUEE.
**Règle R4** : cause DOMINANTE = classe pesant ≥ 40 % des premières infaisabilités. Famille « irréversible » (2+3) ≥ 40 % ⇒ renforce M_val ; famille « ordonnancement » (4+5+6) ≥ 40 % ⇒ renforce M_val (valeur) ET fait passer l'hypothèse « le réseau classe, l'exécuteur exact vérifie » en NOUVELLE hypothèse ; ILLEGAL ≥ 20 % ⇒ renforce M_leg.

## Décision guidage de la recherche (à partir de D1 m5 et D4)
« Apprendre à guider la recherche » est JUSTIFIÉ si : la meilleure action légale du réseau est EQ dans le top-3 dans ≥ 90 % des états faisables visités (m5) ; INJUSTIFIÉ si < 75 % ; entre les deux, non conclu.

## D5. Entraînement (UNIQUEMENT si D1–D4 justifient ; VALIDATION seulement ; même budget que 2b : `Config.v2b()`, mêmes données expertes, K=12, 8+3×3 époques, d=32)
D5a — ARM SANS MÉMOIRE NI RÉCURRENCE (`DiagNet`, variante NO_MEM : pas d'emplacements ni d'état `s` récurrent ; le contexte vient du seul but et du global) : 3 graines (1–3). Référence : FULL 2b graines 1–3 évaluées par le même harnais (VAL_ID + VAL_CAL, instantané final).
Règle D5a : succès moyen (VAL_ID et VAL_CAL moyennés) NO_MEM ≥ FULL − 0,03 ⇒ mémoire/récurrence NON nécessaires (la base de D5b = NO_MEM) ; NO_MEM ≤ FULL − 0,05 ⇒ mémoire utile (base = FULL) ; entre : base = NO_MEM (plus simple).
D5b — UNE seule modification, choisie par les indicateurs : parmi M_val (I_val), M_leg (I_leg), M_hier (I_hier), M_reinj (I_reinj) ne sont éligibles que ceux dont l'indicateur ≥ 1 ; on retient celui d'indicateur MAXIMAL ; s'il n'y en a aucun, AUCUNE modification n'est testée (rapport honnête). 3 graines (1–3) validation d'abord.
Règle D5b : modification « prometteuse » si le gain de succès moyen (VAL_ID, VAL_CAL moyennés) sur la base ≥ +0,08 ET le signe est positif sur ≥ 2/3 des graines ⇒ extension à 10 graines (une seule fois) ; sinon verdict NÉGATIF documenté, pas d'autre modification. Aucun jeu TEST. Si légalité (acceptation des START ≥ 0,95) et pertinence (abandons ≤ 1/épisode) deviennent fiables mais le succès reste < glouton VAL (0,83/0,70) − 0,10, la voie « le réseau classe/propose, l'exécuteur exact vérifie » est proposée comme NOUVELLE hypothèse avec séparation appris/calculé (non implémentée ici).
Légende des modifications : M_val = cible = distribution softmax(−regret/τ) sur les actions EQ (valeur issue du solveur) au lieu du plan unique ; M_leg = perte de légalité (BCE hypo) conservée aussi sur les pas sans plan ; M_hier = sortie P(op)·P(tâche,mode|op) ; M_reinj = réinjection du signal initial `e0` à chaque tour.

## Livrables
`REPORT.md` (établi / conjecturé, causes pondérées, décision, limites), `results/*.csv` bruts, tests JUnit déterministes (solveur contre force brute depuis des états intermédiaires, classification, AUC/ECE sur cas fabriqué, invariance du problème utile sous distracteurs, DiagNet fidèle = CtrlNet).
Exécution lourde : `flock -w 43200 /tmp/deepnet-heavy.lock java -Xmx6g -XX:ActiveProcessorCount=3` depuis une copie de `target/classes` ; 3 fils max.

## Amendements
**Amendement 1 (avant la mesure D1 complète ; pilote de mise au point : 1 graine, nNeeded ≤ 5, non conservé).**
(i) Le pilote a révélé deux faits sur l'outillage, corrigés/dérivés dans de NOUVEAUX fichiers (aucune classe existante modifiée) : l'`ExactSolver` d'origine donne une valeur PESSIMISTE depuis un état atteint par une politique, car (a) il n'envisage jamais l'abandon volontaire d'une tâche utile en cours (relance dans un autre mode) et (b) il abandonne de force un producteur de stock en cours hors fermeture. Détecté par comparaison à la force brute (test `ActionAuditTest`). `ExactSolverFix` (copie, correctifs derrière des drapeaux ÉTEINTS par défaut, identique à l'original quand éteints : testé) fournit les valeurs de référence de D1/D4 (égales à la force brute, testé) ; les ÉTIQUETTES restent celles de `Teacher` (solveur d'origine), et l'écart de valeur original/corrigé est rapporté (colonne `vOrig`).
(ii) Artefact de classification : démarrer une tâche inutile puis l'abandonner dans le même tick ne coûte rien ⇒ ces actions sont « EQ » par la valeur sans être de vraies alternatives. La règle R1 telle qu'écrite (m2) serait donc satisfaite de façon triviale. SANS modifier les seuils, on ajoute la mesure m2* = part d'états faisables contenant ≥ 1 action légale NON étiquetée de classe EQ∪TOL qui soit SUBSTANTIELLE, c.-à-d. ni (START/ABORT d'une tâche hors fermeture de l'objectif) ni (ABORT d'une tâche en cours sans progrès). **I_val = (m2*)/0,25** (et non m2) ; m2 et m4 sont rapportés ; (m4) est calculé de même en excluant ces actions « réversibles » (m4*), seuil 0,20 inchangé : I_val = max(m2*/0,25 ; m4*/0,20).
(iii) Précisions D3 (avant mesure) : « saturation » = part des sorties tanh des tours de messages avec |t| > 0,95 (primaire) ; part des sorties LayerNorm avec |h| > 2 (secondaire). Jeux : VAL_ID (60 instances) pour toutes les graines ; VAL_CAL limité aux 20 premières instances (coût : réseau à n ≈ 60 nœuds).
(iv) Décision de calcul : D1 couvre nNeeded ≤ 6 (VAL_ID), 10 graines 2b FULL + l'expert.

**Amendement 2 (après D1, D2, D3 [VAL_ID] et D4 [FULL 2b] ; AVANT tout entraînement D5).** Indicateurs calculés par les règles fixées (voir REPORT, résultats bruts `results/`) :
I_val = max(m2*/0,25 ; m4*/0,20) = max(0,581/0,25 ; 0,331/0,20) = 2,32 ; I_leg = (états sans plan : 0,212)/0,10 = 2,12, éligible car hypo n'est pas « fiable » au sens de R2 tel qu'écrit (précision du top-1 sur tous les états 0,736 < 0,75 ; cette métrique est plafonnée par les états sans START prêt — rapporté, règle non modifiée) ;
I_hier = |1 − 1,027|/0,30 = 0,09 ; I_reinj = 0 (la saturation tanh DIMINUE avec k). R3 : à k = 16, succès −5,5 points (< 10) et argmax changé 10,3 % (< 20 %) : zone intermédiaire, la cardinalité ne « perturbe » pas au sens de R3 ⇒ I_hier = I_reinj = 0. **Modification retenue par la règle : M_val (2,32 > 2,12).** (Écart faible avec M_leg : mentionné, non rejoué.)
Spécification précise de M_val (fixée ici) : à chaque pas étiqueté, valeur exacte (solveur corrigé, budget 5 000 évaluations par action) de chaque action légale ; cible = distribution UNIFORME sur l'union de (actions légales de valeur optimale, hors actions « réversibles » = START/ABORT d'une tâche hors fermeture de l'objectif et ABORT d'une tâche sans progrès) et (actions étiquetées par Teacher) ; si une valeur n'est pas prouvée à ce budget, repli sur la cible de Teacher pour ce pas ; pas sans plan inchangés (sautés). Le terme μ (=0,5) est conservé tel quel. TOL est exclu de la cible. Aucun autre changement.
Protocole D5 (fixé ici) : D5a = DiagNet NO_MEM (étiquettes Teacher) graines 1–3 ; référence = FULL 2b graines 1–3 évalués par le même harnais (`evalref`). Évaluation = instantané final, exécution libre sur VAL_ID (60) et VAL_CAL (40) ; critère = moyenne simple des deux succès. Règle D5a inchangée (≥ FULL − 0,03 ⇒ base NO_MEM ; ≤ FULL − 0,05 ⇒ base FULL ; sinon base NO_MEM). D5b = M_val sur la base retenue, graines 1–3, gain ≥ +0,08 vs la base ET signe positif sur ≥ 2/3 des graines (graine par graine : même graine, même initialisation) ⇒ 10 graines ; sinon NÉGATIF. Aucun jeu TEST.
