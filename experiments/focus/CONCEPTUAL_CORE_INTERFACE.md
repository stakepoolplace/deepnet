# Phase 6 — interface de noyau conceptuel partagé (aucune fusion)

Livré : `fr.rcrn.core.ConceptualCore` (interface en lecture seule), `ConceptualCores` (adaptateurs pour `CestModel` et `RcrnModel`, qui retournent les INSTANCES du modèle, sans copie), `VocabularyCompatibility` (analyse de deux vocabulaires, union qui conserve les indices du premier, migration d'une table d'embeddings qui recopie à l'identique les lignes existantes). Tests : `ConceptualCoreTest` (3 tests). Aucun modèle, nom de paramètre, ordre de tirage ni format de sauvegarde n'a été modifié.

## Ce que les deux familles partagent réellement
`ConceptEncoder`, `ConceptComposer`, `ThoughtReifier`, `ParamStore` / autodiff, dimension d. Le reste (raisonneur, tâches, configuration, vocabulaire, sérialiseur) diffère. L'interface expose exactement ces quatre éléments plus le nom du vocabulaire.

## Mesure sur les vocabulaires (test `vocabularyAnalysisAndIndexPreservingMigration`)
| | entrées |
|---|---|
| WorldVocabulary (RCRN) | 126 |
| CestVocabulary (CEST) | 321 |
| noms communs | 24 |
| noms communs ayant le MÊME indice | 1 (`<EMPTY>`) |
| conflits de type pour un même nom | 0 |
| union | 423 |
Conséquences : (i) aucune collision de sens (pas de conflit de type) ; (ii) les indices diffèrent presque partout : un encodeur unifié ne peut conserver les indices que d'UN des deux côtés ; l'autre doit être migré par `migrateTable` (lignes recopiées à l'identique, test à l'appui) ; (iii) la table `enc.concept.E` passe de 126 ou 321 lignes à 423 : +102 à +297 lignes de paramètres ; les paramètres des nouvelles entrées sont inutilisés par le modèle d'origine, donc ses décisions ne changent pas si ces lignes ne sont jamais indexées.

## Comment préserver les modèles déjà entraînés (procédure vérifiable, non exécutée)
1. Choisir le vocabulaire de référence (recommandé : CEST, le plus grand, qui porte les modèles des protocoles récents) ; l'union ajoute à la suite les 102 entrées propres à RCRN.
2. Pour chaque ancien modèle : charger avec son sérialiseur d'origine ; migrer `enc.concept.E` avec `migrateTable` (CEST : identité sur les 321 premières lignes ; RCRN : remappage par nom) ; ne toucher à aucun autre paramètre.
3. Test de parité par modèle : décisions et pertes identiques avant et après migration sur un jeu fixé (golden : `JsGoldenCapture`, `GoalBenchmarkTest`, résultats de benchmark d'origine) ; critère : écart nul sur les décisions, écart de perte ≤ 1e-12 (pas d'arrondi supplémentaire puisque les lignes sont recopiées).
4. Le sérialiseur commun lit les deux anciens formats et écrit une version de format explicite.
5. Une fusion neuronale (un seul raisonneur) reste une décision distincte : elle invalide les modèles et exige de réentraîner et de valider sur les deux familles de benchmarks (voir `MERGE_RCRN_CEST_PLAN.md`, option F2). L'option F1 (noyau commun) est compatible avec tout ce qui précède.

## Limites
Seule la couche encodeur/compositeur/réificateur est abstraite ; les têtes de raisonnement ne sont ni unifiées ni comparables ; la migration est vérifiée sur la table d'embeddings (test) mais pas encore sur une chaîne complète « charger → migrer → décider » pour un modèle RCRN entraîné, faute de modèle RCRN de base versionné dans le dépôt (les modèles d'origine ne sont pas rechargeables : `v2_original_unreloadable`).
