# Architecture minimale V20 (proposition, non implémentée) — apprentissage conjoint, contexte, mémoire

Hypothèse **H20 [H]** : primitives sensorimotrices, compétences élémentaires et compétences complexes peuvent être apprises **conjointement** par un seul modèle séquentiel ; les activités complexes pourraient améliorer les capacités élémentaires qu'elles mobilisent (interaction bidirectionnelle). Aucune des références lues ne l'établit (cf. `STUDY_V20.md`).

## 1. Représentation d'une interaction (aucune catégorie fonctionnelle, aucune solution du générateur)
Jetons discrets, vocabulaire ≈ 100 : **actions** (5 primitives ; au niveau macro : REACH(forme), SAISIR/LÂCHER, compétences apprises) ; **formes anonymisées par instance** (permutation aléatoire dans un pool de 60 à chaque instance de monde : le rôle d'une forme n'est donc jamais mémorisable dans les poids, il doit être inféré du contexte) ; **événements** observés (changement de position, de couleur, d'état lit/ouvert, contact main-entité, saisie, avec la forme concernée) ; **position relative signée** main→entité (Δx, Δy ∈ {−,0,+}) pour le niveau primitif (prédisposition P5 de V19, conservée et documentée) ; **drapeaux** (saisie) ; **résultat d'une tentative** (effet obtenu / aucun effet) ; séparateurs de tentative ; **effet recherché** (jeton « effet » : type d'événement + forme) lorsqu'un objectif existe. L'historique récent est le contexte lui-même.
Niveaux : **macro** (≈ 11 jetons par tentative experte de 4 macro-actions), **changements** (≈ 25), **primitif complet** (≈ 190) — `feasibility-tokens-output.txt`.

## 2. Modèle
Décodeur causal pré-LayerNorm réutilisant `SequenceTransformer` et l'autodiff `fr.rcrn.neural.ad` (d ≈ 64, 4 têtes, 4 couches, T ≤ 800 ; aucun LLM préentraîné) ; comparaison avec un MLP sur observation courante (B) et un MLP + agrégat de résumés de démonstrations (« deep sets ») pour distinguer attention et simple contexte.

## 3. Objectifs d'entraînement (précisés, non « token prediction implicite »)
(a) **Clonage de comportement après le prompt** : entropie croisée sur les jetons d'action après la position `from` (perte déjà disponible : `lossFrom`) ; (b) **prédiction des conséquences** : entropie croisée sur les jetons d'événements résultants (modèle prédictif) ; (c) **relabellisation a posteriori des échecs** (analogue de HER [C, non revérifié ici]) : une tentative qui échoue pour l'effet visé est réétiquetée comme démonstration de l'effet qu'elle a effectivement produit : les échecs deviennent des données ; (d) **corrections** : séquences « échec → ajustement → succès » dans la même instance (historiques à progression, comme AD). Décision : action de plus forte probabilité (glouton) ; essais répétés dans le contexte ; aucune sélection par récompense au test.

## 4. Trois formes d'apprentissage (à ne pas confondre)
A **lent** : mise à jour des poids (préentraînement). B **rapide en contexte** : tentatives, échecs, corrections présents dans le contexte, **poids figés** à l'évaluation. C **mémoire épisodique** : stock d'instances passées (résumés de leurs tentatives, clés = profil d'événements/rôles inférés) ; la récupération **ajoute au contexte** des expériences d'autres instances ; aucune modification de poids. Tout gain attribué à C ou B doit être testé à poids figés.

## 5. Origine des données (jamais confondues)
(1) experts (politique P de V19, privilégiée) ; (2) agents V19 (C1/Vs, bruités, avec échecs) ; (3) exploration aléatoire ; (4) rollouts du modèle lui-même ; (5) historiques d'apprentissage avec progression (agent V19 sur plusieurs tentatives de la même instance). Une réussite avec (1) ne démontre aucun développement autonome ; l'acquisition autonome des données est une étape ultérieure.

## 6. Hors périmètre de cette étape
Moteur symbolique, cogd, jeux réservés, phase 5, ARC-AGI-3.
