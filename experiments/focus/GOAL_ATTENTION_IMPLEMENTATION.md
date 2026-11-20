# Variante B — attention relationnelle conditionnée par l'objectif (`cfg.goalAttention`)

Implémentation (worktree `wt-ga`, branche locale, non poussée). Tout changement est marqué `// GA:` ou documenté « GA » et reste derrière `cfg.zoom && cfg.goalAttention` (faux par défaut). Aucun entraînement d'étude n'a été lancé ; TransferBenchmark, `purposes` (5 lignes) et les paramètres existants sont inchangés.

## Ce qui est lu (mode actif)
`pooled` (lu par `skillNet.logits`, `qA`, `qB`, `opSel`, et le routeur/mémoire des variantes B/D non zoom, non concernées) vaut désormais `ZoomBinding.Cycle.goalRead(...)` :
- focale initiale = nœud objectif du FocusGraph (`goalIdx`) ; `rho = zoom.proximity(fg, F0, zoom.setting(relTask))` : directions par saut et profil de résolution APPRIS par la politique de zoom existante (`focus.zoom.policy`) à partir du vecteur de tâche dédié `focus.relTask` ;
- requête = `relTask + gv` (gv = contexte de l'objectif `zc.ctx()`, déjà calculé) ;
- clés = vecteurs de décision (`keyVec` via `nodeVec`) des faits et résultats ACTIFS de l'ensemble actif, plus le vecteur du nœud « rien » (N0) ;
- a priori de focale `beta * log(rho + eps)` restreint à ces nœuds par une matrice de sélection (même technique que `Cycle.focusBias`), via un nouveau `FocusAttention` (`focus.rel`, eps = 1e-3, beta appris, init 1) : le niveau de focalisation est appris ; un nœud hors de portée garde un poids résiduel borné par `beta * log((1+eps)/eps)` ; N0 (non relié à l'objectif) reçoit le plancher et sert de récipiendaire quand rien n'est atteignable ;
- sortie [1 x d] = `pooled`. Aucun nom de concept, aucune règle de domaine / modificateur / chaîne / longueur, aucun parcours codé.

## Ce qui est retiré
`pool()` n'est PAS appelé : ni `poolQuery`/`pooler` (attention de résumé), ni `summaryProj([pending, openResults, results])`. Les comptes globaux n'entrent plus nulle part (test : gradient de `summary.*` = 0 exactement).

## Paramètres ajoutés (créés à la toute fin du constructeur de CestModel, seulement si le drapeau est actif)
`focus.rel.{wq,wk,wv}` (3 d²) + `focus.rel.beta` (1) + `focus.relTask` (d) = 3 d² + d + 1 ; pour d = 32 : 3 105 paramètres. Aucun tirage aléatoire antérieur n'est modifié ; la politique de zoom est réutilisée (pas dupliquée). Les paramètres devenus inertes (`pool.*`, `summary.proj`) restent alloués (compatibilité de forme/ordre) mais ne reçoivent plus de gradient.

## Fichiers touchés
`CestConfig` (+ `goalAttention`, dans `copy()`), `CestModel` (2 champs + 4 lignes en fin de constructeur), `ZoomBinding.Cycle.goalRead`, `CestReasoner` (`goalPooled`, aiguillage d'une ligne, `firstPooled` pour les tests).

## Tests (`GoalAttentionTest`)
1. gradients exacts par différences finies (d = 8, zoom/recursive/activeSet) + gradients non nuls sur `focus.rel`, `focus.relTask`, politique de zoom, nul sur `summary` ;
2. a priori seul (wq = wk = 0) : 3 faits distracteurs sans lien changent `pooled` de 2,6–3,2 % de sa norme (beta = 1 initial ; 0,9–1,2 % avec beta = 3), un fait atteignable (même sujet, autre prédicat/unité) le change 2,5 à 20 fois plus. La part résiduelle provient surtout de l'influence résiduelle (eps) des distracteurs dans les `keyVec`/contexte en amont (beta fixe = 1 dans `focus.key/ctx`), pas de `focus.rel` ;
3. invariance (tolérance 1e-9) à la permutation des faits et au renommage de jetons (embeddings égaux par paire, ontologie vide) ;
4. non-régression drapeau faux : décisions (forçage : compétence|A|B|op ; libre : pas + réponse) de `transfer_Z0RW_physical_seed1.json` sur 10 épisodes (G-1, G-2b, G-3, G-8, TEMP_NATIVE), golden `src/test/resources/ga_golden_Z0RW_seed1.txt` capturé AVANT toute modification de code (commit séparé) ; ignoré si le modèle est absent ;
5. séparation oracle : en libre, trace vide ou absurde ne change rien, drapeau actif.

## Limites
- Les modèles existants ne contiennent pas `focus.rel` : un modèle GA doit être entraîné ; le drapeau ne peut pas être activé sur un modèle chargé (nombre de paramètres différent, refusé par le chargeur).
- `rho` est calculé depuis l'objectif seul : la lecture ne dépend pas de l'accumulateur (pas encore choisi à ce stade) ; la sélection de B reste portée par `focusBias(aNode)` existant.
- `pooled` reste commun à la compétence, aux pointeurs et à l'opération : si les clés sont atteignables mais non pertinentes, l'attention les mélange ; la pertinence réelle est apprise, non garantie.
- Les `keyVec` en amont gardent leur influence résiduelle (eps, beta = 1).
- Aucune conclusion sur la qualité (fumée d'apprentissage seulement).

## Interaction avec `jointStop` (variante C)
Les deux touchent la ligne `pooled`/`skillNet.logits` de `CestReasoner.run` : fusion à faire à la main. D = B + C : `jointStop` doit lire `pooled` (GA) ou, mieux, réutiliser `goalRead` avec l'accumulateur comme focale/requête supplémentaire. Les nouveaux paramètres GA sont en fin de constructeur : à placer avant ou après ceux de `jointStop` de façon cohérente (l'ordre fixe le format des modèles). Le nœud N0 sert déjà de récipiendaire dans `goalRead` comme d'action STOP dans C.
