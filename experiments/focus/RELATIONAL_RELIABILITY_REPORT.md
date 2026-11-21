# Fiabiliser l'apprentissage de la pertinence relationnelle — rapport scientifique

Protocoles : RELATIONAL_RELIABILITY_PREREGISTRATION.md (+ amendement 1) puis INTEGRATION_PREREGISTRATION.md, commités avant les entraînements correspondants. Tableaux complets : RELATIONAL_RELIABILITY_RESULTS.md (9 bras × 10 graines = 90 modèles, dernier instantané, aucune sélection de graine ni d'instantané). Phases 6 : CONCEPTUAL_CORE_INTERFACE.md. Anciens résultats, seuils et CEST-15 (0,50 ; rouge à 0,375) inchangés. Rien n'est poussé.

## 1. Résultats (SS2 : relation et arrêt sur familles vues G, familles inédites H-1..H-6, non-régression)
| bras | supervision / mécanisme | taux SS2 (Wilson 95 %) |
|---|---|---|
| A2 | référence Z0RW | 0/10 (0,00–0,28) |
| B2 | attention depuis l'objectif | 0/10 |
| B2×3 | B2 avec 3× les époques | 0/10 |
| C | B2 + cohérence d'invariance sans étiquette | 3/10 (0,11–0,60) |
| D | B2 + 500 sessions à chaînes concurrentes | **8/10** (0,49–0,94) |
| E | C + D | 5/10 |
| C′ | B2 + partenaires étiquetés (sans cohérence) | 8/10 |
| F1 | D + C′ | 7/10 |
| F2 | D + liaison rôle/entité (RB) | 8/10 (9/10 sur la seule relation/arrêt) |
Fisher : D contre B2 p = 0,001 ; E contre B2 p = 0,033 ; C contre B2 p = 0,21.

## 2. Hypothèses
H-R1 NON soutenue ; H-R2 SOUTENUE ; H-R3 NON soutenue ; H-R4 soutenue ; H-R5 NON soutenue (C′ ≥ C) ; H-R6 soutenue (Spearman validation↔H = 0,99 sur 90 modèles) ; H-F1 NON soutenue (7/10) ; H-F2 NON soutenue (8/10) ; H-F3 : la recette recommandée reste D (taux 0,80 ; à égalité de taux avec C′ et F2, D est la moins coûteuse selon l'ordre pré-enregistré). **Aucune variante n'atteint le critère visé (≥ 0,9) ; l'objectif « apprentissage reproductible » est atteint à 8 graines sur 10, pas davantage.**

## 3. Ce qui est établi
- **La supervision de variantes structurelles fiabilise l'apprentissage** (A2/B2 : 0 ; D, C′ : 8). La relation et l'arrêt sont alors presque parfaits sur familles vues et inédites (G = 1,00, H ≥ 0,98 pour D ; robustesse aux identifiants inédits, topologies inédites et contrefactuels : 100 % sur les graines SS2 testées de C, D, E).
- **La contrainte de cohérence sans étiquette n'est pas le mécanisme** (C 3/10, E 5/10 < D) ; **le calcul supplémentaire non plus** (B2×3 : 0/10).
- **Les échecs restants sont DIFFÉRENTS selon le bras** : D échoue surtout sur la non-régression NO_COMPUTE (graines 5 et 6 : un des deux objectifs de recherche choisit l'autre fait du même sujet ; jamais pour A2) ; C′ sur la relation (graines 5 et 8) ; F2 (RB) ne souffre plus de NO_COMPUTE mais échoue sur la relation en TEMP_NATIVE (graine 3) ou H-3 (graine 6) ; F1 effondre la graine 4 en TEMP_NATIVE et revoit NO_COMPUTE (graines 5, 7). Combiner n'additionne donc pas les qualités : la variabilité résiduelle de l'ordre de 1 à 3 graines sur 10 semble propre à l'entraînement et non au mécanisme.
- **Séparation oracle/réseau** inchangée : la calculatrice exacte exécute, la sélection est apprise (tests OracleSeparationTest).

## 4. Non-régression et état des tests
La suite `fr.rcrn.**` donne 176 tests, 8 échecs et 1 erreur (CEST-15 ; ThoughtsAndReasoningTest ×6 dont 1 erreur ; PlanningAndContextTest ; TrainingIntegrityTest). **Ces mêmes échecs existent à l'identique sur le commit d0021b4, antérieur à tout ce travail** (31 tests des 4 classes : 8 échecs, 1 erreur) : ils sont préexistants, non causés par ces changements, et à traiter séparément (tests RCRN de base). Les tests de ce travail passent (RelationalReliabilityTest, ConceptualCoreTest, RoleBinding*, BindingGeneratorTest, GoalPrior/Goal*, Oracle*, FocusEngine, Cest*Gradient/Modules).

## 5. Limites
Monde synthétique ; 10 graines (8/10 et 9/10 ne se distinguent pas) ; la robustesse n'a pas été évaluée sur Cp, F1, F2 (seulement C, D, E) ; les bras F1 et F2 sont les deux seules combinaisons testées ; D, C′ et F2 voient des distracteurs à l'entraînement (fiabilité mesurée, non généralisation « sans les avoir vus » : celle-ci reste établie par A/B seuls, 0 à 2/10) ; la cause de la défaillance NO_COMPUTE (jetons de prédicat anonymisés, interaction avec l'attention depuis l'objectif) est une conjecture non testée directement (l'ablation RBd du protocole des rôles est sans effet).

## 6. Intégration au modèle
`CestTraining.Recipe` et `trainRecipe` (BASELINE, STRUCTURAL_CORPUS = D, SUPERVISED_AUGMENTATION = C′, STRUCTURAL_AUGMENTED = F1) ; `RoleBinder` (drapeau `roleBinding`, éteint par défaut) fusionné depuis la branche roles-binding ; aucun défaut changé, modèles historiques rechargés à l'identique (tests de parité). **Recommandation d'usage : recette STRUCTURAL_CORPUS (D) ; ajouter `roleBinding` si la défaillance NO_COMPUTE est un enjeu (F2 : 8/10, sans ce collapse) ; et sélectionner la graine sur la validation structurelle (corrélation 0,99 avec le test inédit H), ce qui, avec 8 graines sur 10 réussies, rend la sélection fiable en pratique.**

## 7. Suite
1. Élucider les 1 à 3 graines défaillantes par bras (analyse de la trajectoire d'entraînement, perte par famille) avant d'ajouter des mécanismes.
2. Évaluer la robustesse de F2 et C′ ; et 20 graines pour distinguer 8/10 de 9/10.
3. Traiter les échecs préexistants des tests RCRN de base.
4. L'agent de simulation multi-trajectoires (branche sim-multi-trajectory, experiments/sim/REPORT.md) n'a pas démontré d'avantage : benchmark plafonné ; à reprendre sur un benchmark plus difficile.

## 8. Addendum (2026-11-21) : diagnostic des échecs de D et bras DXT
- Les graines 5 et 6 de D échouent sur NO_COMPUTE parce que l'anonymisation (50 %) des jetons GOAL_* et des prédicats HAS_ID / ARRIVES_AT (même abstraction d'ontologie) supprime l'information qui sépare les deux objectifs de recherche ; l'exempter (bras DX, `dropoutExemptGoalPred`) donne NO_COMPUTE = 1,00 sur 10/10 graines (NO_COMPUTE_DIAGNOSIS_PREREGISTRATION.md).
- Les défaillances restantes étaient des effondrements du transfert physique → temporel (une composante structurelle par modèle ; l'anonymisation de jetons temporels au test ne change rien : TEMPORAL_COLLAPSE_ANALYSIS.md).
- **Bras DXT (DX + 100 épisodes temporels supervisés remplaçant 100 sessions d'origine, budget identique) : 9/10 en SS2, 10/10 sur la relation et l'arrêt, aucun effondrement temporel, NO_COMPUTE 1,00** (TEMPORAL_ANCHOR_PREREGISTRATION.md, prédictions P1–P3 toutes tenues). Premier bras ≥ 0,9. Réserve : DXT n'est plus un transfert zéro-coup (il voit du raisonnement temporel supervisé) ; la généralisation aux structures concurrentes en TEMP reste inédite.
- **Recette recommandée mise à jour** : `STRUCTURAL_TEMPORAL` avec `dropoutExemptGoalPred = true` quand un ancrage temporel supervisé est acceptable ; sinon `STRUCTURAL_CORPUS` (D) avec la défaillance NO_COMPUTE connue.
