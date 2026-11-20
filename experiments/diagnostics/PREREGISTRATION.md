# Pré-enregistrement de l'évaluation de l'évolution RCRN (rédigé AVANT d'entraîner la moindre variante évoluée)

Date : 2026-11-20. Les baselines (A, C) sont déjà mesurées ; aucune variante évoluée n'a été entraînée ni évaluée au moment de l'écriture.

## Évolution testée (minimale, justifiée par le diagnostic)
- **FI — interface factorisée** : un descripteur relationnel ρ calculé UNIQUEMENT à partir du mot de relation (prédicat) ; les modules de décision (pointeurs, sélecteur d'opération, résumé) lisent ρ + g⊙κ où κ est l'embedding composite d'origine (canal « concept spécifique au domaine ») et g un gain appris initialisé à 0. Aucune règle de conversion entre domaines.
- **SM — masquage d'emplacements à l'entraînement** : avec probabilité 0,3 (fixée, non réglée), le sujet et l'unité de chaque fait sont remplacés par `<EMPTY>` ; avec probabilité 0,3 l'objectif de CALCUL (GOAL_COMPUTE, GOAL_COMPARE) devient `<EMPTY>`. Les objectifs de lecture ne sont jamais masqués.
- Variantes comparées (mêmes données, n=500, 24 epochs, mêmes optimiseur/lot/graines 1–3, régime physique seul) : **A**, **C** (déjà entraînés), **A+SM**, **A+FI**, **A+FI+SM**. Paramètres rapportés (FI ajoute ≈ 1 k paramètres, < 1 %).
- Contrôle de non-régression en régime principal (3 graines) pour A+SM, A+FI, A+FI+SM.
- Aucun réglage d'hyperparamètre sur le test ; les valeurs ci-dessus sont les seules essayées.

## Critères (fixés maintenant)
- **P1 (transfert de jetons, critère principal)** : bout-en-bout libre sur **S1** (chaîne de 1, sans distracteur modificateur ; sous-ensemble de TEMPORAL_RELWORDS, jeu inchangé) ≥ 0,60 en moyenne sur 3 graines ET ≥ meilleure baseline + 0,40.
- **P2 (étages, sur S1)** : argument A ≥ 0,90 ; argument B ≥ 0,90 ; structure ≥ 0,90 ; sélection de l'opération ≥ 0,90 ; calcul = 100 %.
- **P3 (non-régression)** : bout-en-bout IID physique (EXPLICIT + IMPLICIT_PHYS) ≥ 0,97 pour les modèles physique seul ; IID du régime principal ≥ 0,97.
- **P4 (attribution)** : SM contribue si S1(A+SM) − S1(A) ≥ 0,10 ; FI contribue si S1(A+FI) − S1(A) ≥ 0,10 ; synergie si S1(A+FI+SM) − max(S1(A+SM), S1(A+FI)) ≥ 0,10.
- **P5 (non-objectif, rapporté sans seuil)** : TEMPORAL_RELWORDS complet, S2–S4 (chaînes de 2 = nouveauté de STRUCTURE), COMPOSITIONAL. On NE s'attend PAS à ce que cette évolution résolve la généralisation de longueur ; tout gain serait un résultat à rapporter, tout échec est attendu. CEST-15 reste rouge tant que son critère d'origine (0,50) n'est pas atteint.
- **Règle d'interprétation** : 3 graines → pas de claim statistique ; un écart n'est dit « net » que si les intervalles min–max ne se chevauchent pas. Si P1 échoue, la conclusion est que l'évolution minimale ne suffit pas.
- **Contrôle anti-raccourci** : sens inverse (physique avec jetons temporels) rapporté pour tous les modèles.
