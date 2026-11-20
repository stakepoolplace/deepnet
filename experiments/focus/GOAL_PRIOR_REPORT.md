# Pertinence non compensable, 10 graines, sélection sans fuite — rapport

Critères : `GOAL_PRIOR_PREREGISTRATION.md` (commité avant toute modification entraînable). Tableaux : `GOAL_PRIOR_RESULTS.md` (taux, détail par graine, sélection), `GOAL_PRIOR_BENCHMARK.md`, robustesse des graines réussies : `GOAL_PRIOR_NEWID_*.md`, `GOAL_PRIOR_CAUSAL_*.md` (résultats bruts dans `experiments/runs/goal*`). Les anciens résultats, seuils et CEST-15 (0,50, rouge : 0,375) sont inchangés. 5 bras × 10 graines = 50 modèles, mêmes données et budget (24 epochs, n = 500, corpus physique à UNE transformation, aucun distracteur ni chaîne concurrente à l'entraînement).

## Incident à connaître
Une première exécution a été lancée par erreur dans le régime principal (mon routage de tâche) : arrêtée dès que le journal l'a montré, artefacts supprimés, routage corrigé et affichage du régime ajouté au démarrage. Aucun résultat de cette exécution n'est utilisé.

## 1. Résultats (graine réussie SS : arrêt exact ≥ 0,80 sur G-2a, G-2b, G-3, G-4, G-5, G-7, G-8 en PHYS ET en TEMP_NATIVE, e2e ≥ 0,95 sur G-1, S1 ≥ 0,90)
| bras | graines réussies | taux (Wilson 95 %) | arrêt exact PHYS / TEMP (moy., min–max) |
|---|---|---|---|
| A (Z0RW) | 0 / 10 | 0,00 (0,00–0,28) | 2 (0–12) / 2 (0–22) |
| B (attention depuis l'objectif, ε = 10⁻³) | 2 / 10 (graines 3, 9) | 0,20 (0,06–0,51) | 38 (0–100) / 21 (0–100) |
| B-H (lecture de l'objectif, ε = 10⁻⁹) | 3 / 10 (2, 4, 8) | 0,30 (0,11–0,60) | 50 (0–100) / 79 (0–100) |
| B-HH (toutes les attentions, ε = 10⁻⁹) | 4 / 10 (4, 5, 6, 8) | 0,40 (0,17–0,69) | 64 (2–100) / 80 (0–100) |
| O (plafond : compteur d'atteignabilité en entrée) | 0 / 10 | 0,00 (0,00–0,28) | 8 (0–60) / 7 (0–70) |
Beaucoup de graines sont partiellement réussies et dépendantes du domaine (par exemple B-H graines 1, 3, 9, 10 : TEMP_NATIVE à 100 %, PHYS à 34 %).

## 2. Verdict des hypothèses pré-enregistrées
- **H-P1 (a priori dur sur la lecture de l'objectif) : NON soutenue, et REJETÉE** au sens du critère (taux 0,30 ≤ taux(B) 0,20 + 0,10).
- **H-P2 (portée globale de l'a priori dur) : NON soutenue** (0,40 contre 0,30 : +0,10, seuil +0,20).
- **H-P3 (plafond d'information) : NON soutenue** — fournir en entrée apprise le compteur d'atteignabilité exact donne **0 / 10**. Le problème n'est donc pas l'accès à l'information : avec le corpus à une transformation, le compteur global et le compteur d'atteignabilité coïncident, rien n'oblige le modèle à utiliser le bon, et il s'appuie sur d'autres indices (contenu). Le diagnostic précédent (l'oracle corrige tout à l'inférence) montrait la suffisance de l'information, pas son apprentissage.
- **H-P4 (références) : CONFIRMÉE** (A 0,00 ≤ 0,2 ; B 0,20 ≤ 0,4).
- **H-S (sélection sans fuite) : SOUTENUE.** En choisissant, dans chaque bras B, la graine au meilleur score sur la validation structurelle (graines 9 500 000+, jamais utilisée pour entraîner ou arrêter), le modèle choisi est une graine réussie à 100 % au TEST (B : graine 9 ; B-H : 2 ; B-HH : 6), avec corrélation de Spearman validation↔test de 0,98 / 0,91 / 0,95. Pour A et O (aucune graine réussie) la sélection ne peut rien faire (test 0,17 et 0,65). Réserve importante : la validation structurelle contient les mêmes TYPES de structure (distracteurs, chaînes concurrentes) que le test ; le gain vient d'une information de sélection, pas de l'entraînement.
- **Critère central** : le modèle apprend à poursuivre uniquement quand la prochaine relation contribue à l'objectif **sans avoir vu de distracteur ni de chaîne concurrente à l'entraînement : démontré pour 9 modèles sur 30 (les trois bras B), 0 sur 20 pour A et O** ; non fiable graine par graine (20–40 %). Analyse exploratoire NON pré-enregistrée : les trois bras B poolés font 9/30 (0,30, Wilson 0,17–0,48) contre 0/20 pour A et O (0,00–0,16) : écart net, ce qui attribue l'effet au MÉCANISME de lecture depuis l'objectif (et non à ε).

## 3. Les 9 graines réussies sont robustes
Sur les 9 modèles réussis (B : 3, 9 ; B-H : 2, 4, 8 ; B-HH : 4, 5, 6, 8), 30 épisodes par cellule :
- **identifiants inédits (NEWID), topologies inédites (TOPO), les deux** : arrêt exact moyen 1,00 en PHYS et TEMP_NATIVE, sauf B-H graine 8 en TEMP (0,98 ; 0,91 ; 0,97) ; rupture de relation (G-9) : 100 % ;
- **contrefactuels** (G-1, G-3, G-8) : permutation des relations → B conforme à la nouvelle structure 1,00 et accord avec l'ancienne 0,00 ; permutation des identités 1,00 ; ajout de concepts sans relation 1,00 ; relation supprimée → arrêt à la rupture 1,00 (0,95 pour B-H graine 8 en TEMP).
L'arrêt de ces modèles dépend donc des relations du graphe et non des identités de concepts.

## 4. Interprétation et ce qui n'est pas établi
- Le corpus à une transformation **sous-détermine** la règle d'arrêt ; l'architecture (lecture depuis l'objectif, sans comptes globaux) rend la solution relationnelle possible et parfois trouvée, mais ni un a priori plus dur ni la fourniture de l'information exacte ne la rend fiable. Le résultat O (0/10) est le plus instructif : **ce n'est pas un problème d'information, c'est un problème de sélection de l'indice par l'optimisation**.
- Non vérifié : pourquoi certaines graines trouvent la solution. Le poids appris de l'a priori n'était pas discriminant ; à poids aléatoires la dérive due aux distracteurs ne dépend pas d'ε (0,158 → 0,165), ce qui l'attribue à la structure du graphe (jetons partagés entre chaîne pertinente et distracteurs) plutôt qu'à une fuite bornée par ε.
- Non exécuté : étude secondaire d'un corpus avec chaînes concurrentes (§ 6 du pré-enregistrement, critère non central) ; régime principal pour les bras B ; plus de 10 graines.
- La graine réussie dépend du domaine pour beaucoup de modèles : la pertinence relationnelle apprise n'est pas systématiquement partagée entre PHYS et TEMP_NATIVE.

## 5. Suite proposée
1. Rendre la règle IDENTIFIABLE par l'entraînement sans dévoiler les distracteurs du test : contrainte d'invariance (perte de cohérence entre un épisode et sa version enrichie de concepts sans relation pertinente, ou perte de permutation de relations) dont le critère se mesure par les contrefactuels, déjà prêts ; à pré-enregistrer.
2. Étude secondaire du corpus avec chaînes concurrentes (déjà pré-enregistrée) pour borner ce que les données apportent.
3. Si une sélection sur validation structurelle est retenue comme protocole, la répéter avec des familles de validation DIFFÉRENTES des familles de test (validation sur G-2..G-5, test sur G-6..G-9) pour mesurer la fuite de la notion de structure.
4. Plan de fusion RCRN / CEST : `MERGE_RCRN_CEST_PLAN.md` (non exécuté, en attente de confirmation).
