# Pré-enregistrement — MVP 0 « contrat et contrôles » (paquet `fr.rcrn.cogloop.env`)

Date : 2026-11-21. Branche `cog-env` (worktree `/home/eric/git/deepnet-cog-env`). Ce document est commité AVANT toute évaluation de bras
(calibration comprise). Aucun seuil n'est modifié après observation ; tout écart ultérieur sera un amendement daté, jamais une réécriture.
Les essais de développement (graine de génération 9, jamais utilisée par les jeux : 24 instances × quelques tailles) ont servi uniquement à
déboguer et à choisir la grille de calibration ci-dessous ; ils ne sont pas des résultats.

## 1. Objet
Définir le contrat (domaine, événements, actions, exécuteur, solveur, jeux, métriques) et construire les CONTRÔLES. Aucun mécanisme « cognitif » ici.
Contexte (experiments/sim/REPORT.md) : un benchmark plafonné et une recherche exacte à budget égal aussi bonne ont déjà invalidé un mécanisme ;
chaque mécanisme futur doit donc gagner sa place contre ces contrôles, sur des tailles où ils ne plafonnent pas.

## 2. Domaine (résumé ; détails dans la Javadoc de `ExecState`)
Tâches avec prérequis, 1–2 modes (durée, demande en ressources renouvelables), consommation de stock au démarrage et production à la
terminaison ; interruptions : baisse temporaire de capacité (`RESOURCE_DOWN`), annulation (`TASK_CANCELLED`), retard (`TASK_DELAYED`) ;
changements d'objectif (`GOAL_CHANGE` : ajout/retrait de buts, nouvelle échéance). Actions : `START(tâche, mode)`, `ABORT(tâche)`, `WAIT`.
Le succès exige l'objectif final atteint avant l'échéance en vigueur, après le dernier événement planifié. L'exécuteur n'a pas de stratégie ;
une action illégale est rejetée sans effet (compte comme violation). Énoncé agent : table des tâches (avec tâches inutiles, ordre et
identifiants permutés), ressources, stocks, objectif, échéance. Il ne contient NI `required`, NI `chainIndex`, NI plan, NI distance au but.
Information indirecte assumée : l'échéance vaut `ceil(T*(1+marge))` où T* est l'optimum rétrospectif (une borne, pas un plan).

## 3. Jeux
Graines : train 1001, validation 2002, test 3003. Signature structurelle (Weisfeiler–Lehman, invariante aux renommages ; échéances exclues),
générés dans l'ordre train → validation → test avec rejet des signatures déjà vues. Identifiants/ressources/stocks : réservoirs disjoints par jeu.
- TRAIN : 200 instances, 4–7 tâches nécessaires, formes CHAIN_FORK, LAYERED, DIAMOND.
- VAL_ID : 60 instances, mêmes tailles, + forme INTREE (inédite au train).
- VAL_CAL : 40 instances par taille de l'échelle {8,10,12,14,16,18} (n..n+1 tâches nécessaires), formes de VAL_ID. Sert à calibrer.
- TEST : 100 instances à la taille calibrée (n..n+1) : moitié « TAILLE » (formes connues, plus grandes, structures inédites), moitié « FORME »
  (LATTICE, SKIP : jamais vues). Distribution d'événements identique partout : profils NONE 10 %, INTERRUPT 30 %, GOAL 20 %, BOTH 40 %.
Un oracle exact rétrospectif (connaissance complète du scénario) prouve la faisabilité et T* ; toute instance non prouvée est rejetée (biais
vers des instances où la preuve est atteignable : limite documentée, budget d'oracle 3·10^6 évaluations).

## 4. Bras
(a) `RANDOM_VALID` : uniforme sur les actions légales (plancher structurel attendu ≈ 0 % dès ~8 tâches) ; `RANDOM_FOCUSED` : uniforme sur les START légaux
de la fermeture de l'objectif + WAIT (référence aléatoire non plancher) ; 5 graines d'agent chacun.
(b) `GREEDY_LOCAL` : tâche nécessaire démarrable la plus longue d'abord, mode faisable le plus court, sans anticipation.
(c) `SEARCH_B<b>` : recherche exacte (DFS + bornes + mémoïsation) via l'exécuteur, budget TOTAL d'évaluations par épisode, replanification à chaque
événement exogène, moitié du budget restant par planification, repli glouton si épuisé. Budgets : 100, 300, 1000, 5000 ; référence de calibration
B_ref = 300 ; plafond en ligne `SEARCH_B300000` (informatif).
(d)/(e) bras LLM : spécifiés dans un AMENDEMENT daté (section 9) avant leur évaluation. Tant que l'amendement n'est pas exécuté : NON EXÉCUTÉS.

## 5. Métriques
Succès (but atteint avant échéance, STUCK = échec), respect des contraintes (succès avec 0 action rejetée ; rejets moyens), coût (actions START+ABORT,
WAIT, évaluations), ratio temps de fin / T* sur les succès, récupération après interruption (succès conditionnel aux épisodes avec ≥ 1 interruption),
succès avec changement d'objectif, succès sans événement, transfert (TAILLE vs FORME), variance entre graines d'agent (écart-type des taux par graine)
et entre blocs de 20 instances, intervalle de Wilson 95 % sur les épisodes.

## 6. Calibration (VALIDATION uniquement, jamais le test)
Grille : taille ∈ {8,10,12,14,16,18} × marge ∈ {0,05 ; 0,1 ; 0,2 ; 0,4 ; 0,8} ; 40 instances par taille (mêmes structures pour toutes les marges). Mesurer
RANDOM_VALID, RANDOM_FOCUSED, GREEDY_LOCAL, SEARCH_B300. Une cellule est de niveau :
- 1 si RANDOM_FOCUSED a au moins un succès ET au moins un échec, et GREEDY_LOCAL et SEARCH_B300 sont dans [5 %, 95 %] ;
- 2 si seuls GREEDY_LOCAL et SEARCH_B300 sont dans [5 %, 95 %] (RANDOM_* alors déclarés « plancher ») ;
- 3 sinon.
Choix : le meilleur niveau atteint ; à niveau égal, la plus grande taille, puis la plus petite marge. Si aucune cellule de niveau 1–2 : calibration
déclarée ÉCHOUÉE, la cellule la moins mauvaise (min du max des écarts à 50 % de GREEDY et SEARCH_B300) est utilisée et signalée. La taille et la marge
choisies s'appliquent à tous les jeux (train, validation, test). Le test n'est PAS utilisé pour ajuster quoi que ce soit ; si les contrôles y
plafonnent (0 % ou 100 %), cela sera rapporté tel quel.
RANDOM_VALID est rapporté mais ne conditionne pas le choix (plancher à 0 % attendu dès 8 tâches).

## 7. Hypothèses (non-directionnelles sur la valeur absolue)
H1 exécuteur : 0 divergence entre l'exécuteur et le vérificateur indépendant (tests JUnit) ; les plans de l'oracle se rejouent à l'identique.
H2 non-fuite : aucun mot interdit / ordre de solution dans les sorties agent (tests JUnit).
H3 ordre des contrôles sur la cellule calibrée (VAL_CAL) : SEARCH_B5000 ≥ SEARCH_B300 ≥ GREEDY_LOCAL ≥ RANDOM_FOCUSED en taux de succès.
H4 le budget compte : SEARCH_B100 < SEARCH_B1000 de façon visible (intervalles de Wilson disjoints) à la cellule calibrée.
H5 interruptions : les contrôles réussissent moins avec interruption que sans (taux_interr < taux_plain), l'écart de SEARCH étant inférieur à celui de GREEDY.
H6 transfert : les contrôles agnostiques à la structure n'ont pas d'écart TAILLE/FORME au-delà de leurs intervalles de Wilson.
Critères de validité du MVP 0 : H1 et H2 satisfaites (bloquantes) ; calibration de niveau ≤ 2 ; sinon le MVP 0 est déclaré incomplet.
Résultat honnête attendu possible : H3–H6 réfutées ; elles seront rapportées comme telles.

## 8. Limites connues (déclarées d'avance)
Oracle rétrospectif ≠ optimum en ligne (les événements sont inconnus à l'avance : SEARCH_B300000 donne le plafond en ligne, qui peut être < 100 %) ;
restriction de l'espace d'actions de l'oracle (pas d'ABORT volontaire d'une tâche utile hors surcharge) validée contre une force brute complète sur
petites instances seulement ; collision de hachage 64 bits de la mémoïsation négligée ; signature WL = invariant, pas un test d'isomorphisme ;
échéance dérivée de T* ; tâches ≤ 18 nécessaires (ladder borné par le coût de l'oracle) ; un domaine d'ordonnancement ne prouve rien sur d'autres domaines.

## 9. Amendements
### Amendement 1 (2026-11-21) — bras (d) et (e) avec un LLM local réel ; pré-enregistré AVANT leur évaluation
État au moment de l'amendement : calibration FAITE (cellule choisie : taille 18, marge 0,05, niveau 1 ; `results/calibration.csv`, `results/chosen.properties`) et
contrôles (a)–(c) évalués (`results/controls_*.csv`). Les bras LLM n'ont été évalués sur AUCUN jeu de validation ni de test ; seuls 5 épisodes de
développement par bras (graine de génération 9, jamais utilisée par les jeux) ont mesuré le débit et vérifié le harnais (`results/llm_timing_dev_*.csv`,
`llm_logs/timing_dev_*`) : 10 épisodes, 0 succès (boucles d'actions rejetées) — observé, pas ajusté.

Modèle principal : `qwen2.5:3b` via Ollama (3 B, Q4), nommé « qwen2.5:3b local (3 B, Q4) ». Aucune généralisation à d'autres LLM. Déterminisme : température 0,
graine 42, `think=false`, `num_ctx` 16384, sortie contrainte par schéma JSON (verbe ∈ {START, ABORT, WAIT} ; tâche ∈ identifiants de l'ÉNONCÉ ; mode entier borné) ;
la grammaire ne consulte jamais l'état ni la légalité : l'exécuteur reste le seul vérificateur. Réponse invalide (HTTP, JSON, champ manquant) = erreur de
format comptée puis WAIT ; jamais corrigée. Journal intégral des prompts et réponses : `llm_logs/prompts_*.jsonl`.
- (d) « LLM seul, objectif + contexte » : prompt = règles générales + énoncé en texte + les 12 dernières lignes d'événements (paraphrases d'entraînement) + temps courant ;
  aucune mémoire ni état dérivé.
- (e) « LLM avec mémoire et planification textuelles » : le modèle fabrique LUI-MÊME un plan textuel une seule fois (liste ordonnée tâche/mode, appel « PLAN » au début),
  puis chaque décision reçoit la mémoire (journal de texte + extraction par motifs `TextMemory` : terminé, en cours, capacités, stocks, retards, objectif, échéance)
  + le plan conservé tel quel + les lignes du tick. Aucun plan de référence ni solution dans aucun prompt (test `NonLeakTest`).
Protocole de l'épisode inchangé : une action par appel ; plus de 20 rejets consécutifs = STUCK (échec) ; plafond de 250 appels par épisode (au-delà : WAIT sans appel,
compté `cappedSteps`).
Effectifs FIXÉS d'avance (débit mesuré ≈ 10–20 s/épisode sur 5+5 épisodes de développement) : VAL_ID 60, VAL_CAL 40 (taille calibrée), TEST 100 (50 TAILLE / 50 FORME, ordre du jeu), 1 graine
(déterministe), soit 200 épisodes par bras ; au plus 250 appels × 400 épisodes = 100 000 appels ; durée estimée 1–3 h. Aucune sélection d'épisodes.
Métriques : celles de la section 5 + appels, jetons de prompt/sortie, secondes, erreurs de format, motifs des rejets (hallucination d'actions = rejets
PREREQ_MISSING/CAPACITY/STOCK/ALREADY_*), cohérence exécuteur/vérificateur, succès conditionnel aux interruptions/changements d'objectif (perte d'objectif).
Hypothèses (non directionnelles a priori) : H7 les bras LLM n'atteignent pas GREEDY_LOCAL sur VAL_CAL/TEST ; H8 (e) ≥ (d) ; H9 le taux d'actions rejetées est non nul.
Un résultat de 0 % sera rapporté comme tel (le plafond bas des bras LLM n'invalide pas le MVP 0 : la non-saturation exigée porte sur les contrôles (a)–(c)).
Bras SECONDAIRE optionnel : `gemma4:e4b` (8 B, Q4, 9,6 Go) sur TEST seulement, n = 20 (10 TAILLE + 10 FORME), même protocole, UNIQUEMENT sous
`/tmp/deepnet-heavy.lock` et jamais avec un autre JVM lourd, modèle libéré ensuite (`keep_alive` 0) ; exécuté seulement si le temps le permet, sinon « NON EXÉCUTÉ ».
Bras optionnel « Transformer local (petit) » (`RN.transformer`, entraîné depuis zéro par imitation) : infrastructure implémentée (`LocalFormat`, `LocalTransformerClient`,
`LocalTrainer`), NON ENTRAÎNÉ ni évalué à ce stade ; déclaré NON EXÉCUTÉ.

### Amendement 2 (2026-11-21, avant l'évaluation de VAL_CAL et TEST par les bras LLM) — effectifs réduits, gemma4 retiré
Motif, purement de calcul et non conditionné au résultat : le débit réel de la boucle d'évaluation est ≈ 30 s/épisode (jusqu'à 250 appels par épisode, jetons de prompt élevés), soit ≈ 5 fois
plus lent que l'estimation de l'amendement 1 (10–20 s mesurés sur les épisodes de développement, qui s'arrêtaient tôt en STUCK). L'évaluation de 400 épisodes prendrait plusieurs heures.
Transparence : au moment de cet amendement, 41 épisodes VAL_ID du bras (d) et 15 du bras (e) avaient été exécutés (0 succès, aucun épisode exclu) ; VAL_CAL et TEST n'avaient pas été exécutés.
Nouveaux effectifs FIXES : VAL_ID = 30 (les 30 premières instances), VAL_CAL = 20, TEST = 40 (20 TAILLE + 20 FORME, premières instances du jeu, ordre alterné) ; 1 graine ; 2 bras ; au plus 250 appels/épisode.
Les épisodes VAL_ID déjà exécutés au-delà de 30 sont conservés dans le journal et exclus des agrégats. Tout le reste de l'amendement 1 est inchangé.
Bras `gemma4:e4b` : RETIRÉ (décision de l'utilisateur : trop lourd pour cette machine) ; déclaré NON EXÉCUTÉ.
