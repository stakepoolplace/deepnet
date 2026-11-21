# Pré-enregistrement — MVP 6 « apprendre ce qui mérite d'être mémorisé et consolidé » (`fr.rcrn.cogloop.memory`)

Commité AVANT toute expérience (calibration comprise). Aucun seuil ne sera modifié après observation. Tout écart = amendement daté, commité avant
l'évaluation concernée, et signalé dans le rapport. Rien n'est poussé. CEST-15 et toutes les classes existantes (dont `ContextMemory`) restent inchangés.

## 1. Question et trois fonctions distinctes
Une mémoire épisodique bornée vaut-elle mieux quand ce qu'elle retient est choisi par une SAILLANCE APPRISE (combinaison de signaux mesurables) que par
sélection uniforme, FIFO, nouveauté seule, surprise seule ? Trois fonctions séparées, chacune ablatable :
1. CONSERVATION (`EpisodicMemory`) : capacité bornée K, éviction par politique (`RetentionPolicy`) ; provenance intacte.
2. RÉCUPÉRATION associative (`AssociativeModel`) : attention clé-valeur ; clés = projection apprise `Wk` du vecteur (situation, objectif, décision) ; valeur =
   résidu (conséquence observée − prédiction paramétrique). Lecture seule.
3. APPRENTISSAGE HORS LIGNE (`ReplayConsolidator`, désactivable) : rejeu des épisodes RETENUS qui met à jour des poids (tête paramétrique `g` et clés `Wk`).
   C'est la seule « consolidation » au sens des poids ; `ContextMemory.consolidate` n'en fait pas partie (simple marqueur).
Signaux de priorité (analogues fonctionnels, pas des émotions), calculés à l'écriture à partir de l'épisode et de l'état courant de la mémoire/du modèle seulement :
surprise = |conséquence observée − prédiction courante| ; utilité-but = part du chemin critique du but touchée par la décision (proxy calculé, voir limites) ;
nouveauté = distance (vecteur standardisé) au plus proche épisode retenu ; coût d'erreur = conséquence observée (regret normalisé). La FORMULE de combinaison
n'est pas écrite en Java : `SaliencyScorer` à paramètres appris (linéaire ou petit MLP, entraîné par stratégie d'évolution sur des flux de méta-entraînement
disjoints ; sélection du type de scorer sur validation).

## 2. Banc autonome (`memory.bench`), indépendant du futur contrôleur
Source : `cogloop.env` (ExecState, Generator/Datasets, agents GREEDY / SEARCH_B300 / RANDOM_VALID, ExactSolver). Épisode = (situation = vue d'état exacte, objectif,
décision = une action START/WAIT/ABORT prise par l'agent source, conséquence = REGRET observé = temps de fin optimal en ligne après l'action − temps de fin optimal
en ligne avant l'action, calculé par `ExactSolver.solveOnline` ; le WAIT inclut les événements exogènes réels du tick), provenance (agent, instance, pas).
Étiquette normalisée y = min(regret, R=8)/8 ; états sans plan faisable → y = 1 ; épisodes dont une résolution est tronquée (budget 30 000 évaluations) écartés.
Vecteur x (≈18 réels, indépendants des noms) = situation (fraction restante, marge, prêts, en cours, utilisation max, perturbation) + objectif (CP/échéance, charge, taille)
+ décision (type, nécessaire, queue/CP, durée/min, demande, consomme/produit, descendants). Jeu de traits A (sans trait relatif entre alternatives) par défaut ;
jeu B (A + queue relative à la meilleure alternative prête) n'est utilisé que si A plafonne à 0 en calibration (décision prise sur validation seulement).
Flux : N épisodes tirés du pool (40 % SEARCH, 25 % GREEDY, 35 % RANDOM_VALID), bien plus que la capacité K. Redondance : les trajectoires SEARCH/GREEDY répètent des
situations faciles (regret 0). BRUIT PIÈGE : chaque épisode, avec probabilité ν, voit sa conséquence OBSERVÉE remplacée par un tirage uniforme {0..8}/8 indépendant de
la décision (bruit irréductible). Il ressemble à une erreur à forte surprise et à coût élevé : retenir les erreurs est un piège. Les étiquettes propres et l'indicateur de bruit
ne sont JAMAIS visibles de la mémoire/du modèle/du scorer (seulement de l'évaluation et de l'oracle).
Évaluation = sondes : états de futures instances inédites, tous les candidats (START légaux + WAIT, ≤ 8, plafonnés), regret VRAI (propre) par le solveur ; états non triviaux
(au moins un candidat de regret 0 et un de regret > 0). Métrique primaire : TAUX DE CHOIX OPTIMAL (argmin de la conséquence prédite a regret 0 ; égalités → plus petit indice).
Secondaire : MSE sur le regret propre ; chance = fraction moyenne de candidats de regret 0. Familles de sondes : ID (familles d'entraînement, 5–7 tâches), TRANSFERT =
TAILLE (familles connues, 8–9 tâches) + FORME (LATTICE, SKIP jamais vues ; 6–8 tâches). Test : Split.TEST ; calibration/méta-sondes : Split.VALIDATION (dont INTREE).

## 3. Bras (même capacité K, même budget d'entraînement : B pas de rejeu par bloc de 200 épisodes + pas final fixés, mêmes initialisations)
UNIFORM (réservoir) ; FIFO ; NOVELTY ; SURPRISE ; ERROR_ONLY (coût seul : le piège explicite) ; FIXED_EQUAL (somme égale des 4 signaux standardisés) ;
SALIENCE_LEARNED (scorer appris, 4 signaux) ; ORACLE_PROBE (borne : sélection avant gloutonne sur étiquettes PROPRES minimisant l'erreur de régression à noyau
sur les sondes ; version VAL pour la validation, version TEST = borne avec fuite de test, signalée comme telle). Ablations (scorer REAPPRIS sans le signal) :
−surprise, −utilité, −nouveauté, −coût ; REPLAY_OFF (même sélection que SALIENCE_LEARNED, `g` et `Wk` figés à l'initialisation ; récupération seule). Bras pleine-mémoire
propre (FULL_CLEAN : N épisodes sans bruit, sans limite de capacité) = plafond du modèle pour la calibration.

## 4. Calibration (VALIDATION uniquement, 5 graines, UNIFORM/ORACLE_VAL/FULL_CLEAN/chance)
Grille : K ∈ {24, 48, 96} × N ∈ {600, 1200} × ν ∈ {0,15 ; 0,30}. écart = ACC(FULL_CLEAN) − chance. Cellules ÉLIGIBLES : chance + 0,25·écart ≤ ACC(UNIFORM) ≤
chance + 0,75·écart (ne plafonne ni à 0 ni à 100 %) ET ACC(ORACLE_VAL) − ACC(UNIFORM) ≥ 0,05 (marge d'amélioration). Choix : marge ORACLE−UNIFORM maximale, égalité → plus petit K.
Si aucune cellule n'est éligible : le rapport l'indique, la cellule de plus grande marge est utilisée et la conclusion est déclarée non calibrée. Type de scorer (linéaire vs MLP 4→4→1) :
meilleur fitness de méta-validation (pas de test). Hyperparamètres ES fixés d'avance : population 12, 25 générations, σ initial 0,4 décroissant ×0,95, 2 flux de méta-entraînement
(pool disjoint de celui de l'évaluation), fitness = taux de choix optimal sur sondes de méta-validation (VAL, ≥ 300 états) − 1e-3·MSE ; nombres communs aléatoires.

## 5. Protocole de test
10 graines (flux, bruit, initialisation du modèle, ES, méta-flux indépendants par graine ; sondes de test FIXES, donc la variance de sondage n'est pas dans la variance inter-graines :
limite déclarée). Test exécuté UNE fois. Comparaisons appariées par graine, test exact de permutation par retournement de signe (2^10 configurations, unilatéral), α = 0,05.

## 6. Critères (seuils fixes)
C1 : ACC_TRANSFERT(SALIENCE_LEARNED) − ACC_TRANSFERT(UNIFORM) ≥ +0,03 en moyenne ET p ≤ 0,05.
C2 : idem (≥ +0,02, p ≤ 0,05) face à FIFO, à NOVELTY et à SURPRISE, chacun séparément.
C3 (pas de piège des erreurs) : rapport RN = P(bruit | retenu) / P(bruit | flux) de SALIENCE_LEARNED ≤ 1,25 ET inférieur à celui de SURPRISE (p ≤ 0,05) ; l'exactitude n'est
pas inférieure à UNIFORM (C1). Rapporté aussi : proportion d'erreurs observées retenues, d'erreurs vraies retenues, et utilité marginale des erreurs retenues.
C4 (signaux) : au moins un retrait de signal réduit ACC_TRANSFERT d'au moins 0,015 (p ≤ 0,05) ; sinon « signaux redondants ».
C5 (rejeu) : REPLAY_OFF < SALIENCE_LEARNED d'au moins 0,03 (p ≤ 0,05) ; sinon « le rejeu hors ligne n'apporte rien mesurable ici ».
C6 (pondération apprise) : SALIENCE_LEARNED − FIXED_EQUAL ≥ +0,02, p ≤ 0,05 ; sinon « apprendre la pondération n'est pas montré ».
C7 (borne) : fraction de l'écart UNIFORM→ORACLE_TEST comblée par SALIENCE_LEARNED, rapportée (indicatif ≥ 0,25).
Verdict : « saillance apprise utile » ssi C1, C2 (les trois) et C3 ; « partiellement » si C1 seul ; sinon « non démontré ». C4–C7 sont rapportés quel qu'en soit le résultat.
Résultats négatifs rapportés tels quels, avec variance par graine et p exacts.

## 7. Limites assumées d'avance
Utilité-but = proxy calculé (pas une mesure causale) ; régression à une étape (pas de crédit temporel) ; bruit injecté (pas naturel) ; une seule famille de sondes figée ;
l'oracle est une borne heuristique (régression à noyau) pas un optimum ; les signaux utilisent l'état courant du modèle (non stationnaire) ; extrapolation aux tâches
non ordonnancement non testée ; les ES peuvent sur-ajuster la méta-validation (c'est pourquoi le test est séparé).

## Amendement 1 (2026-11-21, avant le test ; aucune donnee de test observee)
Calibration et selection du scorer executees sur VALIDATION uniquement (results/calibration.md, scorer_selection.md, chosen.properties) : cellule K=96, N=600, bruit 0,30, jeu de traits A ;
scorer MLP4 (4->4->1). Precisions d'implementation non specifiees plus haut : pente du glissement = pool de 400 instances (A) / 250 (B), echeance slack 0,5, blocs de 200 episodes x 30 pas de rejeu + 150 pas finaux,
lot 24 + 48 references, Adam lr 0,01, tete 16 unites, cles dimension 8 ; sondes 4 etats/instance (~275 etats par famille). Le test (10 graines) sera lance une fois avec ces valeurs.
