# Diagnostic des graines défaillantes de D (NO_COMPUTE) — intervention pré-enregistrée (EXPLORATOIRE, post hoc)

Rédigé le 2026-11-21 AVANT d'entraîner le bras DX. Statut : exploratoire, déclenché par la question « pourquoi D échoue aux graines 5 et 6 ? » ; il ne remplace aucun critère d'INTEGRATION_PREREGISTRATION.md.

## Observations (lecture seule, TrainCountProbe et NoComputeProbe)
- Les répartitions d'objectifs de recherche du corpus de D ne distinguent pas les graines défaillantes (LOCATE 90 / IDENTIFY 237 pour la graine 5 ; 102 / 242 pour la 6 ; la graine 3, qui réussit, a 63 / 269).
- Dans les modèles défaillants, le pointeur A choisit le MÊME prédicat quel que soit l'objectif : graine 5, toujours ARRIVES_AT (GOAL_IDENTIFY faux, GOAL_LOCATE juste) ; graine 6, toujours HAS_ID (GOAL_LOCATE faux). Les modèles sains choisissent selon l'objectif. Le modèle défaillant n'a donc pas appris la correspondance objectif → prédicat.
- Dans le code : GOAL_LOCATE et GOAL_IDENTIFY partagent la même abstraction (ABS_GOAL_LOOKUP), HAS_ID et ARRIVES_AT partagent ABS_ID_PRED (CestOntology), et ZoomBinding.token() remplace par un vecteur aléatoire, avec la probabilité nameDropout = 0,5 par épisode, TOUT jeton non abstrait, y compris les jetons d'objectif et de prédicat. Dans un épisode anonymisé, le jeton d'objectif lu par le moteur de zoom est un vecteur aléatoire, de même chaîne d'abstractions pour les deux objectifs : il n'existe plus aucun signal pour choisir le prédicat.

## Hypothèse H-X
L'anonymisation des jetons d'objectif et de prédicat (et non des noms d'entités) est la cause de la défaillance NO_COMPUTE de la famille B : la correspondance objectif → prédicat n'est apprenable que sur la moitié non anonymisée des épisodes, contre l'autre moitié qui impose un choix sans information.
## Intervention
Bras **DX** = bras D (même corpus, même budget, mêmes graines 1–10, dernier instantané) avec le drapeau `dropoutExemptGoalPred` : les jetons commençant par GOAL_ et les prédicats HAS_ID et ARRIVES_AT ne sont JAMAIS anonymisés ; tous les autres jetons (noms d'entités, unités, valeurs, autres prédicats) le restent à 0,5. Le drapeau est éteint par défaut (comportement historique inchangé).
## Prédictions fixées d'avance
- P1 : NO_COMPUTE.free ≥ 0,90 pour les 10 graines de DX (D : 8/10) ; en particulier les graines 5 et 6.
- P2 : le taux SS2 de DX ≥ 0,9 (≥ 9/10).
- P3 (contrôle) : aucune dégradation de la relation/arrêt (score G ≥ 0,99, score H ≥ 0,97 en moyenne) ni de la robustesse aux identifiants inédits (inchangé car les noms d'entités restent anonymisés).
Verdict : H-X est soutenue si P1 tient ; si P1 échoue (≥ 1 graine sous 0,90 pour NO_COMPUTE), H-X est réfutée comme cause suffisante. Limites : 10 graines ; un seul prédicat/objectif exempté ; ne teste pas les autres jetons de raisonnement (opérateurs REL_PLUS…, prédicats temporels).
