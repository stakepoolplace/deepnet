# Variante C — sélection conjointe NEXT/STOP (`cfg.jointStop`) : implémentation

Note d'implémentation (branche `wt-js`). Aucun modèle d'étude n'a été entraîné ; seuls des tests et une fumée minimale ont été exécutés. Toutes les modifications du raisonneur sont marquées `// JS:` et gardées derrière `cfg.jointStop` (faux par défaut).

## 1. Flux avant / après

Avant (drapeau faux, inchangé) : `pooled` (contenu + comptes globaux) → compétence = skillNet(zMix, objectif, pooled) → A (requête contient la compétence) → B (requête contient la compétence et A ; N0 candidat) → opération.

Après (drapeau vrai) :
1. `pooled` = lecture par attention seule ; le terme `summaryProj(pending, openResults, results)` est supprimé.
2. A : requête = (zMix, objectif, **vecteur nul**, pooled) ; pointeur, masque et biais de focale inchangés.
3. B : UN pointeur joint sur les opérandes actifs ET N0 (= STOP) ; requête = (zMix, objectif, **vecteur nul**, vecteur de A) ; mêmes caractéristiques de relation (`pointerFeatures` avec tip = A) et même biais ρ du zoom (`focusBias(A, NEXT)`).
4. Compétence **déduite** : logits = skillNet(zMix, objectif, pooled) + jsSkill(vec(A) ‖ vec(B))·E^T, puis masque additif −1e9 : B = N0 ⇒ seules les compétences à un opérande ; sinon seules celles à deux opérandes.
5. Opération : sélecteur inchangé (reçoit la compétence déduite).

## 2. Partition d'arité (générique)
`SkillRegistry.requiresSecondOperand()` : une compétence qui supporte ADD, SUB, MUL ou CMP exige deux opérandes ; les autres (CONV, NONE) en exigent un. Aucun nom de compétence n'est lu (ARITHMETIC, COMPARISON = deux ; CONVERSION, LOOKUP = un, par construction du registre actuel ; vérifié par test).

## 3. Entraînement
Pertes en TRAIN : NLL pointeur A (cible A de référence) ; NLL pointeur B joint (cible B de référence, N0 pour les pas à un opérande — déjà le cas dans les traces) ; CE de la compétence sous masque cohérent avec le B de référence ; CE de l'opération et ctxOpHead (mêmes pondérations) ; composition. TF : A et B de référence forcés pour la suite ; la compétence prédite est l'argmax masqué selon le B de référence, la compétence exécutée est celle de la référence. FREE : A = argmax qA, B = argmax du pointeur joint (N0 inclus), compétence = argmax masqué selon ce B. Garde-fou : si une trace de référence était incohérente (compétence exclue par le masque), la perte de compétence est omise (jamais observé : un test vérifie la cohérence des traces).

## 4. Ce qui est lu / retiré
Lu par la décision de continuer (B) : contexte zMix, objectif, vecteur de A, caractéristiques LOCALES par nœud (FOCUS, DERIVED, CONSUMED, NULL, NEXT(A), SUIT_UN_NŒUD), ρ du zoom depuis A. Retiré : la compétence des requêtes de A et de B ; les comptes globaux `pending/openResults/results` de `pooled` (donc de la requête de A, du skillNet, du sélecteur d'opération, du routeur et de la lecture mémoire s'ils existent). **Reste lu** : le contenu de `pooled` (attention sur tous les opérandes actifs, requête = objectif) et, en variante émergente, le contexte émergent calculé sur tous les concepts actifs : ce sont des lectures pondérées, pas des comptes, mais elles dépendent de l'ensemble actif ; la dérive qui en résulte est mesurée (§ 6) et c'est un point à surveiller lors de l'étude.

## 5. Paramètres ajoutés
Un seul module, créé à la TOUTE FIN du constructeur de `CestModel` et seulement si `jointStop` : `js.skill` (MLP 2d → hidden → d). d=32, hidden=64 : 2·32·64+64 + 64·32+32 = **6 240 paramètres** (d=8, h=16 : 408). Test : les paramètres existants ont les mêmes noms et les mêmes valeurs initiales qu'un modèle sans le drapeau (tirages aléatoires non perturbés). `summary.proj` existe toujours (non lu, gradient nul) pour conserver le format des modèles.

## 6. Tests (`src/test/java/fr/rcrn/unit/JointStopTest.java`)
1. Gradients exacts par différences finies (d=8, h=16, 2 têtes ; zoom + récursif + ensemble actif ; avec et sans émergence + mémoire) : erreur < 1e-4 ; `js.*` reçoit du gradient ; `summary.*` gradient nul.
2. Cohérence : sur 51 épisodes (familles G, NESTED, implicites) et 9 modèles aléatoires (dont des modèles où STOP est rendu attractif), 451 pas libres (117 STOP, 334 transitions) et tous les pas forcés : jamais de compétence à deux opérandes avec B = N0, jamais de compétence à un opérande avec B ≠ N0.
3. Pas de comptes globaux : (i) multiplier les poids de `summary.proj` ne change aucune décision en mode joint (et change toutes les décisions en mode non joint : le test discrimine) ; (ii) dérive moyenne |Δ| du poids STOP en ajoutant 1 / 3 faits distracteurs sans relation (modèles aléatoires) : conjoint 2,1e-4 / 6,2e-4 ; non joint 2,0e-4 / 6,2e-4. **À l'initialisation aléatoire, la dérive est comparable** : l'absence de comptes est structurelle (point i), mais les distracteurs modifient encore le score par la normalisation du softmax et par le contenu de `pooled`. Seul l'entraînement dira si cela suffit ; aucune conclusion ici.
4. Non-régression : décisions (compétence|A|B|opération en forçage ; réponse en libre) de `transfer_Z0RW_physical_seed1.json` sur 10 épisodes fixes comparées à `src/test/resources/golden_js_z0rw_seed1.json`, capturé AVANT toute modification du code (sur les classes compilées du checkout propre) : égalité exacte.
5. Séparation oracle : en libre, trace vide, absurde ou réponse masquée ne changent aucune décision (drapeau actif, avec et sans émergence).
Suites existantes passées : CestGradientTest, FocusEngineTest, RecursiveProtocolTest, GoalBenchmarkTest, OracleSeparationTest (le test statique d'OracleSeparationTest sur les lignes de `CestReasoner` reste vrai : ces lignes sont conservées).

## 7. Limites
- **NESTED** (conversion d'unité) : « A sans compétence » est ambigu (A = fait en minutes ≠ accumulateur) ; non corrigé (axe distinct). Comportement en fumée : voir § 8.
- La compétence n'est pas totalement indépendante du contexte : `skillNet` lit toujours zMix, objectif et `pooled` (sans comptes) en plus de A et B.
- L'opération n'est pas masquée par la compétence (spec : inchangée) ; un incompatibilité compétence/opération reste une erreur d'exécution explicite.
- Les modèles existants (Z0RW…) ne sont pas utilisables avec le drapeau : `js.skill` doit être entraîné et le B joint n'a pas été appris sans compétence.

## 8. Fumée d'apprentissage (non une étude)
`JointStopSmoke` (Z0RW + `jointStop`, graine 1, PHYSICAL_ONLY, n=40, 2 époques, `CestTraining.train`) : aucune exception, gradients finis, perte d'entraînement par époque 10,05 puis 6,19, validation affichée 0,25, 2,5 s au total, 149 487 paramètres (dont 6 240 `js.*`). Rien n'est conclu sur la qualité (2 époques sur 40 exemples).

Comportement en forçage sur 20 épisodes NESTED (même modèle, non étudié) : 80 pas ; compétence correcte 60 ; A correct 60 ; B correct 40 ; opération correcte 20 ; sur les 40 pas à un opérande, B = N0 est prédit 40 fois sur 40. Ces nombres décrivent seulement un modèle quasi non entraîné ; ils servent à montrer que la famille NESTED traverse le chemin joint sans erreur.

## 9. Interaction avec `goalAttention` (variante B, autre worktree)
- `goalAttention` remplace la source de `pooled` ; en mode conjoint, `pooled` n'a déjà plus de comptes : l'union B + C se réduit à `pooled` = lecture focalisée depuis l'objectif (le point `// JS:` dans `pool()` doit retourner APRÈS le calcul de la lecture focalisée, ou être supprimé si `goalAttention` remplace toute la fonction).
- Le bloc `// JS:` de déduction de compétence lit `pooled` via `skillNet.logits(zMix, gv, pooled)` : il hérite automatiquement de la nouvelle source.
- Le pointeur B joint n'utilise pas `pooled` (sa requête = zMix, objectif, 0, A) ; la requête de A l'utilise. Conflit probable seulement dans `pool()` et sur la ligne de `qA` (`cfg.jointStop ? noSkill : skillEmb`).
- Fusion : `CestConfig` (champ + copy), `CestModel` (champ `jsSkill` + une ligne en fin de constructeur), `SkillRegistry` (méthode ajoutée), `CestReasoner` (≈ 25 lignes marquées `// JS:`).
