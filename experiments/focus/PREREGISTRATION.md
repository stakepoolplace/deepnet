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

---
## AMENDEMENT 1 (2026-11-20, après lecture des résultats E1/E2 de la version 1 du moteur — conservés dans `e1e2_results_v1_FAILED.md`)

**Résultat v1 (critères H1/H2 NON satisfaits)** : commandes à 1 saut (IN, OUT, REL) top-1 = 1,00 ; commandes à 2 sauts OUT2 = 0,06, SIB = 0,01 (sous le hasard 0,10/0,14) ; masse de ρ sur la cible OUT2 0,36, SIB 0,12. M1 (relations 1 saut) : OUT2 0,32, SIB 0,08 ; M1+ (traits 2 sauts fournis à la main) : 1,00.

**Diagnostic (mathématique, pas un défaut d'entraînement)** : (i) le profil de résolution `w_m = softmax(−λm)` est décroissant : un nœud à m = 2 ne peut jamais dépasser un nœud à m = 1 → impossible de viser « exactement 2 sauts » ; (ii) un mélange de directions STATIONNAIRE (même μ à chaque saut) ne peut pas exprimer « monter puis descendre » sans placer autant de masse sur « monter deux fois » (le grand-parent, de masse 1, bat chaque frère, de masse 1/|frères|).

**Amendement unique (moteur v2)** : la politique de zoom produit (a) un mélange de directions PAR SAUT, μ_1…μ_T (parcours non stationnaire : `ρ = Σ_m w_m f P_1 … P_m`) et (b) un profil de résolution w libre sur les sauts (softmax de logits appris), qui remplace λ (le profil v1 reste disponible via `fixed`). Reste générique (aucun nom, aucun domaine), continu, différentiable, borné (sous-stochastique).

**Garde-fous** : les critères H1/H2a/H2b/H2c sont INCHANGÉS ; un seul ré-essai, sur de NOUVEAUX épisodes de test (graines différentes) ; la v1 reste rapportée comme échec ; si la v2 échoue aussi, l'échec est rapporté. Risque reconnu : le moteur a été modifié après observation de ces mondes synthétiques ; E5/E6 (monde CEST) n'ont pas été lancés et utiliseront la v2 sans autre modification. Si M1+ (traits fournis à la main) égale la v2, l'apport de la v2 est l'AUTOMATISATION de la composition de sauts, pas une capacité nouvelle.

---
## AMENDEMENT 2 (2026-11-20, après lecture des résultats E3/E4 v1 — conservés dans `e3e4_results_v1_FAILED.md`)

**Résultat v1 (H3a, H3b, H4 NON satisfaites ; H3c satisfaite)** : retrouve le bon prototype 0,93 (baseline moyenne des constituants 1,00 → la non-infériorité H3a échoue) ; porte 0,47 (hasard) ; rappel avec mémoire 0,19 (sans mémoire 0,32) ; validité structurelle 1,00. Diagnostic : cos(embedding créé, prototype) = 0,47 seulement ; 0,41 arête de similarité créée en moyenne.

**Causes identifiées (défauts de PROTOCOLE et de conception, pas de seuil)** : (i) l'entraînement n'utilisait que 10 prototypes : le compositeur les a mémorisés au lieu d'apprendre à composer → mauvaise généralisation aux catégories inédites, donc embedding mal aligné, donc peu d'arêtes de similarité (donc E4 sous le hasard : une focale sans arête n'atteint rien) ; (ii) la porte est un Linear de la MOYENNE des constituants : elle ne peut pas mesurer la dispersion, c'est-à-dire la cohérence → précision de porte ≈ hasard par construction.

**Amendement unique (E3/E4 seulement ; E1/E2 et le moteur de zoom ne changent pas)** : (a) prototypes tirés à NEUF à chaque épisode d'entraînement (diversité de catégories non bornée) ; (b) l'entrée de la porte du `FocalComposer` ajoute la dispersion pondérée des constituants (statistique générique du second ordre, calculée à partir des seuls embeddings et poids). Critères H3a/H3b/H3c/H4 INCHANGÉS ; un seul ré-essai ; la v1 reste rapportée comme échec ; si la v2 échoue, l'échec est rapporté.

---
## AMENDEMENT 3 — V3 : raisonnement récursif et jetons non familiers (2026-11-20, rédigé AVANT tout entraînement V3)

**Événement préalable (bug corrigé, à connaître pour lire les résultats E5/E6 de la v2)** : la liste statique des noms d'abstractions (`CestOntology`) était remplie en parallèle par 8 threads pendant l'entraînement : 36 lignes au lieu de 24, ordre non déterministe. Les résultats E5/E6 publiés (Z0 : S1 = 0/100/100) restent exacts pour leur JVM mais ne sont pas reproductibles (modèles sauvegardés non rechargeables, archivés dans `experiments/models/v2_original_unreloadable/`, runs dans `experiments/runs/transfer_v2_original/`). **Ré-entraînement dans une JVM déterministe** (même code, mêmes graines, régime physique) : Z0 S1 = 100/100/100, Z2 = 100/100/17, Z0-p0 = 0/0/0. L'instabilité rapportée était donc en grande partie un artefact du bug. Les chiffres de la v2 « reproduite » font désormais foi ; les anciens sont conservés comme historique.

**Diagnostic des échecs résiduels (`zoom_failure_diagnostic.md`)** : (1) mots temporels NATIFS (BEFORE_BY / AFTER_BY, jamais vus en raisonnement) : chaînes de 1 modificateur = 100 % sur toutes les graines, ADD et SUB (le transfert fonctionne) ; toute la perte d'opération « 0,67 » vient des chaînes de 2. (2) Chaînes de 2 : au 2ᵉ pas, la compétence prédit « terminer » et le pointeur B échoue (0 %) : l'état de progression (comptes de résultats) et les indices (un résultat comme opérande A) n'ont jamais été rencontrés à l'entraînement physique (profondeur 1). (3) Z2 graine 3 : compétence fausse au pas 1 tant que les jetons non familiers perturbent la lecture (0,17 → 0,80 quand on les anonymise au test).

**Modifications V3 (décidées sur ce diagnostic)** :
- **V3a — raisonnement récursif** : le résultat réifié reprend le rôle relationnel de ce qu'il remplace (arête ABOUT de l'objectif ; les faits qui suivaient le modificateur consommé le suivent) ; l'accumulateur sert de repère « suivant » ; l'état de progression retire les comptes de résultats (il ne dépend plus de l'historique). L'étape 2 devient structurellement identique à l'étape 1. C'est une propriété du CYCLE de raisonnement RCRN (réécriture de graphe), indépendante du domaine et du moteur de zoom.
- **V3b — jetons non familiers** : au TEST, les jetons jamais vus en raisonnement (suivi par le modèle, sérialisé) sont anonymisés comme à l'entraînement. Évalué activé et désactivé sur les mêmes modèles.
- **V3c — porte de focale** : l'entrée de la porte du compositeur utilise la dispersion des constituants RETENUS (pas de tous les nœuds). E3/E4 rejoués.

**Variantes** : Z0R (zoom + récursif, p = 0,5), Z2R (+ émergence + mémoire). Mêmes données, 24 epochs, n = 500, 3 graines, physique seul et régime principal. Comparées à Z0/Z2 (v2 reproduite), A, C, A+FI.

**Critères (fixés maintenant)**, moyennes sur 3 graines :
- **R1 (longueur, principal)** : bout-en-bout libre sur S3 ≥ 0,50 ET sur S4 ≥ 0,50 (physique seul ; v2 : 0).
- **R2** : TEMPORAL_RELWORDS complet ≥ 0,60 ET TEMPORAL_NATIVE complet (ontologie correcte) ≥ 0,60.
- **R3 (étages)** : sur TEMPORAL_NATIVE complet, argument A, argument B, structure, opération ≥ 0,90 ; calcul 100 %.
- **R4 (suit le graphe)** : opération NATIVE avec ontologie correcte ≥ 0,90 ; PERMUTÉE ≤ 0,30.
- **R5 (non-régression)** : S1 ≥ 0,95 en moyenne avec minimum ≥ 0,90 ; IID physique ≥ 0,97 ; IID du régime principal ≥ 0,97.
- **R6 (composition)** : COMPOSITIONAL (régime principal) ≥ 0,50 (critère CEST-15 d'origine, INCHANGÉ).
- **R7 (robustesse)** : aucune graine avec S1 < 0,90 ; V3b ne dégrade pas S1 ni IID de plus de 0,02 ; l'effet de V3b est rapporté.
- **R8 (porte)** : E3b ≥ 0,90 après V3c.
- **Attribution** : V3a contribue si S3(Z0R) − S3(Z0) ≥ 0,20.
- Interprétation : 3 graines ; « net » seulement si les intervalles min–max ne se chevauchent pas. Un échec est rapporté tel quel ; aucune autre itération sur ces jeux sans nouvel amendement.

---
## AMENDEMENT 4 — V4 : réécriture de graphe complète (2026-11-20, rédigé AVANT tout entraînement V4)

**Résultat V3 (physique seul, 3 graines ; `v3_results.md`)** : **R1 NON satisfait** (S3 = S4 = 0 % pour Z0R et Z2R), R2, R3, R4 non satisfaits ; R5 satisfait (S1 = 100/100/100 pour Z0R et Z2R, IID 100 %) ; R7 : V3b neutre (aucun changement). **V3a n'a eu aucun effet** : étages identiques à la v2 reproduite (structure 80, argument B 80 sur TEMPORAL_NATIVE). R4 : l'opération suit le graphe (permutée 0–2 %) mais plafonne à 0,66 à cause des chaînes de 2. Le régime principal V3 n'a PAS été exécuté (interrompu pour passer à V4).

**Diagnostic de l'échec de V3a** : à l'entraînement physique (profondeur 1), le pas 2 contient toujours un résultat et des nœuds consommés, le pas 1 jamais ; le marqueur « résultat » (caractéristique `isResult` des pointeurs, vecteur propre aux résultats dans le graphe de focalisation) et les nœuds consommés restent visibles : « un résultat existe → terminer » est un prédicteur parfait, indépendant du nombre de modificateurs restants. La réécriture partielle de V3a ne rendait pas l'étape 2 identique à l'étape 1.

**V4 (une seule modification, même famille)** : réécriture complète = (i) les nœuds consommés quittent l'ensemble actif lu par les décisions (ils restent dans le graphe pour la provenance) ; (ii) le résultat est un fait ordinaire : même vecteur de nœud que les faits, hérite des arêtes de jetons (sujet, prédicat, unité) de l'accumulateur qu'il remplace, plus ABOUT et AFTER déjà ajoutés en V3a ; (iii) aucun marqueur « résultat » ne parvient aux décisions. Variantes **Z0RW**, **Z2RW** (zoom, anonymisation 0,5, récursif + ensemble actif ; Z2RW ajoute émergence et mémoire). Z0R/Z2R (V3a) sont conservées comme référence.

**Critères : R1 à R8 et attribution INCHANGÉS (amendement 3)**, sauf l'attribution, mesurée aussi contre V3a : S3(Z0RW) − S3(Z0R) ≥ 0,20. Un seul essai V4. Si R1 échoue, l'échec est rapporté ; la généralisation de longueur n'est alors pas obtenue par réécriture de graphe, et toute suite exigera un nouvel amendement. Rappel : le régime principal (R5/R6) est exécuté pour V4 ; les baselines Z0/Z2 en régime principal sont ré-entraînées (v2 reproduite).

---
## AMENDEMENT 5 — CORRECTION D'IMPLÉMENTATION des nœuds résultat (2026-11-20, avant toute ré-exécution)

**Défaut découvert** (trace pas à pas d'une chaîne de 2, `Chain2Trace`) : `ZoomBinding` repérait les nœuds résultat par un préfixe d'identifiant (« RESULTAT »), alors que leurs identifiants sont de la forme `C100` (« RESULTAT_k » n'est qu'un libellé). Conséquences : dans TOUTES les variantes zoom (v2 reproduite, V3, V4), les résultats n'ont reçu ni vecteur de clé ni vecteur d'opération issus du zoom (repli sur l'embedding composite brut), ni le vecteur partagé, ni — pour V4 — l'héritage de jetons ; de plus la substitution de code V4 correspondante n'avait jamais été appliquée (écart de mise en forme du source). **V4 n'a donc jamais été exécutée telle que pré-enregistrée**, et V3a non plus (partiellement). Les résultats V3/V4 de `v3_results.md` et les chaînes de 2 des variantes zoom antérieures sont ENTACHÉS. Le diagnostic de transfert sur chaînes de 1 (S1, NATIVE chaîne 1) n'est pas concerné (aucun résultat n'est lu avant le pas 2).

**Correction** : détection par provenance (`SKILL_RESULT`). Test de régression ajouté. **Aucun changement de conception ni de critère** : R1–R8 et l'attribution sont inchangés (amendements 3 et 4). Tout ce qui est zoom est ré-entraîné avec le code corrigé : physique seul Z0, Z2, Z0R, Z2R, Z0RW, Z2RW ; régime principal Z0, Z2, Z0RW, Z2RW (Z0-p0 : conservé, non ré-entraîné, il ne concerne que S1/anonymisation). Anciens résultats archivés dans `experiments/runs/transfer_pre_resultfix/` (NON comparables). Un seul ré-essai par variante.

---
## AMENDEMENT 6 — modificateurs distracteurs dans le corpus d'entraînement physique (2026-11-20, rédigé AVANT tout entraînement correspondant ; après lecture des résultats physique seul corrigés de Z0RW)

**Résultats V4 corrigés (physique seul, 3 graines ; `v3_results.md`)** : **Z0RW : S3 = 100/100/100** (chaînes de 2 sans distracteur modificateur, alors que l'entraînement ne contient que des chaînes de 1 : la réécriture de graphe produit la généralisation de longueur) ; S1 = 100 ; TEMPORAL_RELWORDS 0,70 et NATIVE 0,75 (R2 satisfait) ; opération NATIVE 1,00 correcte / 0,00 permutée (R4 satisfait). **R1 NON satisfait** : S4 = 0,13 (chaîne de 2 avec un fait modificateur distracteur) ; S2 (chaîne de 1 + distracteur) = 0,13 en libre bien que l'argument B et l'opération soient à 100 % en forçage. Z0R (V3a) : S3 = 0. Z2R/Z2RW : instables (S1 de 0,29 à 0,94), contrairement à la lignée Z0.

**Diagnostic (S2/S4)** : la décision « continuer ou terminer » échoue dès qu'un fait modificateur NON enchaîné reste actif. Dans le corpus d'entraînement, tout fait modificateur non consommé appartient à la chaîne : « un modificateur reste → continuer » et « un successeur existe dans la séquence → continuer » sont indiscernables. Raccourci de même nature que le sujet AJUSTEMENT (non résolu par les données).

**Modification (données d'entraînement SEULEMENT ; jeux de test, métriques, modèle inchangés)** : `PHYSICAL_ONLY_DISTRACTORS` = corpus physique d'origine + n/2 = 250 épisodes physiques contenant un fait modificateur distracteur (même forme et même sujet AJUSTEMENT/EXPR qu'un modificateur, mot de relation tiré au hasard, valeur typée compatible, SANS lien de séquence ; trace de référence inchangée). Rien n'est retiré. Variante **Z0RW-D** (Z0RW + ce corpus), 3 graines. Comparaison de référence : Z0RW (sans). **Ce changement adapte la distribution d'entraînement à une propriété connue des jeux de test (présence de distracteurs modificateurs) ; il est déclaré comme tel**, c'est un contre-exemple générique (négatifs contrastifs), pas un exemple temporel.

**Critères** : R1 (S3 ≥ 0,50 ET S4 ≥ 0,50) ; en plus S2 ≥ 0,50 ; R2, R3, R4, R5 inchangés ; non-dégradation : S3(Z0RW-D) ≥ S3(Z0RW) − 0,05. Attribution : les distracteurs contribuent si S4(Z0RW-D) − S4(Z0RW) ≥ 0,20. Régime principal non concerné (corpus principal inchangé). Un seul essai. Si R1 échoue encore, l'échec est rapporté.
