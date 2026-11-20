# Pré-enregistrement — moteur de zoom attentionnel générique (rédigé AVANT toute expérience ou tout entraînement du moteur)

Date : 2026-11-20. État au moment de l'écriture : le moteur (`fr.rcrn.focus`) et ses 19 tests unitaires existent ; aucune expérience d'apprentissage n'a été lancée. Anciens benchmarks, jeux de test et seuils : inchangés (références : `experiments/cest_report.md`, `experiments/diagnostics/`).

## Le moteur (rappel de la formulation retenue)
`a_i = softmax_i( q·k_i/√d + β·log(ρ_i + ε) )`, `ρ = Σ_m w_m(λ) f P^m`, `P = μ0 I + μ1 U + μ2 D + μ3 L`. ρ = proximité de diffusion (marche aléatoire) depuis la focale f ; μ = direction (reste, monter, descendre, latéral) ; λ = résolution continue ; U/D/L = opérateurs dérivés de la structure typée avec portes apprises par type de relation ; β appris ; ε fixe (influence résiduelle bornée). Remplace la distance −λD(i,f,z) de la proposition initiale : définie pour des graphes à plusieurs parents, transversaux et cycliques, différentiable, bornée. Le moteur ne lit ni nom ni domaine.

## Principe de séparation
**Naviguer dans un graphe n'est pas apprendre une abstraction utile.** Les expériences E1–E4 mesurent des CAPACITÉS du mécanisme (sur des mondes structurels sans signification) ; seules E5 (transfert) et E6 (composition), sur le monde CEST, mesurent si un système ENTRAÎNÉ exploite des abstractions utiles. Un succès de E1–E4 n'autorise aucune conclusion sur E5/E6.

## E1 — navigation hiérarchique (mondes structurels, domaines d'entraînement ≠ domaines de test)
Graphes hiérarchiques aléatoires (plusieurs parents, relations transversales), embeddings aléatoires non informatifs, tailles et profondeurs plus grandes en test. Commandes : IN, OUT, OUT2, SIB, REL. La politique de zoom apprend (commande → direction/résolution).
- H1 : masse de ρ placée sur l'ensemble cible, en test, ≥ 0,85 pour les commandes à 1 saut (IN, OUT, REL) et ≥ 0,60 pour celles à 2 sauts (OUT2, SIB). Référence de hasard : |cible|/n.

## E2 — qualité de l'attention (mêmes mondes)
Précision top-1 (argmax dans l'ensemble cible) en test. Comparés : M0 attention sans focale ; M1 « ancien moteur » = attention à biais de relations 1 saut vers la focale (caractéristiques observables apprises, comme `ContextualAttention`) ; M1+ idem avec caractéristiques 2 sauts fournies à la main ; M2 zoom.
- H2a : M2 ≥ 0,85 de précision globale en test. H2b : sur OUT2 et SIB, M2 − M1 ≥ +0,15. H2c (non-infériorité, pas de supériorité attendue) : sur IN/OUT/REL, |M2 − M1| ≤ 0,10. M1+ rapporté : s'il égale M2, l'avantage est l'automatisation de la composition, pas l'expressivité.

## E3 — création de focales (mondes à prototypes latents)
Les membres d'un groupe sont des bruitages d'un prototype latent d'une catégorie ; un jeu d'activation est cohérent (une catégorie) ou mêlé. Le compositeur propose un embedding et une porte d'acceptation.
- H3a : l'embedding du nouveau nœud retrouve le bon prototype parmi 10 (précision ≥ 0,90) ; non-infériorité à la moyenne des constituants (≥ baseline − 0,02 ; aucune supériorité revendiquée). H3b : porte ouverte ↔ jeu cohérent, précision ≥ 0,90. H3c : validité structurelle (nœud + arêtes constituant→nouveau) 100 %.

## E4 — rappel de focales (mondes à prototypes latents, poids figés)
Une focale créée dans un épisode de démonstration est mémorisée ; dans un nouvel épisode (autres nœuds), la question porte sur les membres de cette catégorie.
- H4 : avec mémoire, top-1 ≥ 0,80 ; sans mémoire ≤ hasard + 0,10 ; poids strictement identiques avant/après.

## E5 — transfert physique → temporel (monde CEST + ontologie, entraînement physique seul, 3 graines, 24 epochs, n = 500)
Variantes entraînées : **Z0** (zoom, contextes sans émergence ni mémoire, « anonymisation des feuilles » p = 0,5), **Z0-p0** (ablation : p = 0), **Z2** (zoom + émergence de focale + mémoire de focales, p = 0,5). Baselines déjà mesurées : A, C, A+FI. L'ontologie (arêtes « est un » entre jetons physiques ET temporels et des abstractions partagées) est fournie comme CONNAISSANCE de fond dans tous les épisodes ; aucune règle physique → temporel n'est codée. Anonymisation = pendant l'entraînement, l'embedding de chaque jeton feuille est remplacé, avec probabilité 0,5 par épisode, par un vecteur aléatoire.
- P1 (principal) : S1 (chaîne de 1 modificateur, sans distracteur) de TEMPORAL_RELWORDS, bout-en-bout libre ≥ 0,60 en moyenne sur 3 graines et ≥ meilleure baseline + 0,40, pour Z0.
- P2 : étages sur S1 ≥ 0,90 (argument A, B, structure, opération) ; calcul 100 %.
- P3 : non-régression IID physique ≥ 0,97 ; IID du régime principal ≥ 0,97.
- P4 (la décision suit-elle le graphe ?) : sur TEMPORAL_NATIVE (mots BEFORE_BY/AFTER_BY, jamais vus en raisonnement ; jeu NOUVEAU, graine fixe, ajouté sans toucher aux anciens) pour le modèle satisfaisant P1 : précision de l'opération avec l'ontologie correcte ≥ 0,90 ; avec l'ontologie PERMUTÉE (les deux mots échangent leur abstraction) ≤ 0,30 ; indice de sensibilité = correcte − permutée ≥ 0,50 ; ontologie SUPPRIMÉE pour les jetons temporels : rapporté.
- P5 (attribution) : l'anonymisation contribue si S1(Z0) − S1(Z0-p0) ≥ 0,10.
- Règle d'interprétation : 3 graines ; « net » seulement si les intervalles min–max ne se chevauchent pas. Si P1 échoue, le transfert n'est pas obtenu, quelles que soient les performances de E1–E4.

## E6 — généralisation compositionnelle (régime principal, 3 graines)
Jeu COMPOSITIONAL d'origine, critère d'acceptation d'origine CEST-15 = 0,50 INCHANGÉ. Aucune attente de succès (la généralisation de longueur n'est pas visée) ; résultat rapporté tel quel, comparé à A, C, A+FI.

## E4c / E3c — focales dans CEST (Z2, régime principal, 3 graines)
- E4c : sessions de convention (jeu d'origine) : réutilisation Z2 avec mémoire ≥ 0,90 ; sans mémoire (ablation) ≤ 0,60 ; comparaison à D (94,3 %, déjà mesuré).
- E3c : taux d'épisodes où une focale est créée et validité structurelle ; rapporté.

## Coûts
Paramètres, temps d'entraînement, temps d'inférence rapportés pour chaque variante. Aucun réglage d'hyperparamètre sur les jeux de test ; un seul réglage par variante (déclaré dans le code et ci-dessus).
