# Pré-enregistrement — fiabiliser l'apprentissage de la pertinence relationnelle

Rédigé le 2026-11-21 AVANT toute modification entraînable de ce protocole. Suite de `GOAL_PRIOR_REPORT.md` : l'attention depuis l'objectif (B) produit une politique d'arrêt robuste mais qui n'émerge que dans 2 graines sur 10 ; ni un a priori dur, ni l'information exacte en entrée (bras O : 0/10) ne la fiabilisent ; le corpus à une transformation sous-détermine la règle. Anciens résultats, seuils et CEST-15 (0,50, rouge : 0,375) INCHANGÉS.

## 0. Cohérence avec l'état du travail (tensions reconnues)
1. **Changement de statut du critère central.** Les bras C, D, E reçoivent une supervision qui contient distracteurs et/ou chaînes concurrentes : ils NE démontrent PAS la généralisation « sans les avoir vus ». Cette démonstration reste celle des bras A et B d'origine (0/10 et 2/10, `GOAL_PRIOR_RESULTS.md`). Le nouvel objectif est la FIABILITÉ (taux de graines réussies) ; la généralisation est mesurée sur des FAMILLES STRUCTURELLES INÉDITES (§ 4), absentes de tout corpus d'entraînement.
2. **Budgets.** « Comparable » = mêmes époques, même nombre d'épisodes de base par époque, même optimiseur, même nombre de mises à jour. Le calcul diffère (l'invariance traite jusqu'à 3 partenaires par épisode de base : ≈ ×3 de passes avant/arrière) : documenté ; un contrôle à calcul égal est prévu (§ 3).
3. **Séparer invariance et corpus.** La contrainte de cohérence n'apporte AUCUNE étiquette sur les partenaires qui préservent la solution (ils sont tirés vers la décision du graphe de base) ; l'augmentation SUPERVISÉE (étiquette du partenaire) est un bras de contrôle distinct. Sinon l'invariance serait confondue avec un corpus enrichi.
4. **Protocole commun.** Les modèles A et B historiques ont été entraînés avec sélection du meilleur instantané sur la validation d'origine ; pour une comparaison propre, A et B sont RÉ-ENTRAÎNÉS sous le protocole commun P2 (dernier instantané, aucune sélection d'instantané ni de graine). Les anciens A et B (10 graines) restent comme références historiques.
5. **Ne pas confondre fiabilité et sélection.** Les analyses de sélection de graine sur validation (H-S de l'étude précédente) sont refaites avec des familles de validation DIFFÉRENTES des familles de test, mais ne définissent pas la réussite d'un bras.

## 1. Hypothèses
- **H-R1** : la contrainte d'invariance seule (C) augmente le taux de graines réussies par rapport à B2 d'au moins +0,3.
- **H-R2** : le corpus à chaînes concurrentes seul (D) l'augmente d'au moins +0,3 par rapport à B2.
- **H-R3** : la combinaison (E) donne un taux ≥ max(C, D) et ≥ 0,8, avec écart-type inter-graines du score structurel ≤ 0,15.
- **H-R4** : l'amélioration persiste sur les familles inédites H (pas seulement sur les familles G vues à l'entraînement).
- **H-R5 (attribution)** : l'effet de C n'est pas dû au seul calcul supplémentaire (contrôle B2×3) ni à la seule augmentation supervisée (contrôle C′).
- **H-R6** : la sélection de la graine sur une validation de familles G prédit la réussite sur familles H inédites (Spearman ≥ 0,7) ; sinon la sélection ne sert pas à fiabiliser.

## 2. Variantes (10 graines chacune : 1–10 ; graine s = graine d'initialisation ET de génération du corpus)
| bras | architecture | corpus d'entraînement | supervision / contrainte |
|---|---|---|---|
| **A2** | Z0RW | corpus physique d'origine (1 transformation) | supervision d'origine |
| **B2** | Z0RW-GA (attention depuis l'objectif, ε = 10⁻³) | idem A2 | idem |
| **C** | B2 | idem | + CONTRAINTE d'INVARIANCE (§ 5) |
| **D** | B2 | 1000 sessions d'origine + 500 sessions STRUCTURELLES (§ 6) | supervision sur chaînes concurrentes |
| **E** | B2 | corpus de D | + contrainte d'invariance |
| contrôle **C′** (secondaire) | B2 | idem A2 | augmentation SUPERVISÉE des partenaires (étiquette), SANS cohérence |
| contrôle **B2×3** (secondaire) | B2 | idem A2 | 72 époques (calcul comparable à C) |
Références historiques non re-entraînées : A (0/10), B (2/10), O (0/10), B-H, B-HH.
Budget commun P2 : 24 époques, lot 8, Adam 3e-3, anonymisation 0,5, 1500 sessions par époque (D et E : 1000 + 500), dernier instantané (aucune sélection), initialisation identique à graine égale pour la partie commune. Différences de supervision (documentées) : C et E ajoutent des partenaires et une perte de cohérence ; D et E remplacent 1/3 des sessions d'origine par des sessions structurelles ; B2×3 triple les époques.
Hyperparamètres FIXÉS ici, non réglés : poids de cohérence λ = 1,0 ; part structurelle = 1/3 ; T = 1 (pas de température) ; lissage ε = 10⁻⁹. Une analyse de sensibilité (λ ∈ {0,3 ; 3}) n'est lancée qu'APRÈS le test final, et seulement descriptive.

## 3. Calcul
C et E traitent par épisode de base jusqu'à 3 partenaires : ≈ ×3 en passes avant/arrière. Contrôle B2×3 : même nombre approximatif de passes sans contrainte. Les temps d'entraînement et d'inférence sont rapportés pour chaque bras.

## 4. Données
- **Entraînement** : `CestData` (régime physique, graine s) ; D, E : + sessions structurelles (§ 6), graines de base 9 600 000+ distinctes du test et de la validation ; surface d'entraînement, domaine PHYS seulement.
- **Validation (séparée)** : familles G-2..G-9 (déjà définies), STD, PHYS et TEMP_NATIVE, longueurs 2–3, graines de base 9 500 000, 20 épisodes par cellule ; sert à l'analyse de sélection et aux diagnostics, JAMAIS à entraîner, à arrêter ou à régler.
- **Test G (types vus par D et E, épisodes inédits)** : banc réservé 9 400 000+, STD ; 30 épisodes par cellule ; et conditions NEWID, TOPO, NEWID_TOPO pour les graines réussies.
- **Test H (FAMILLES INÉDITES, absentes de tout corpus d'entraînement ; graines 9 700 000+)**, relevant = chaîne de séquence (AFTER) issue de la base liée à l'objectif : H-1 chaîne concurrente aux MÊMES jetons, mots et unités que la chaîne pertinente ; H-2 chaîne concurrente longue (L+3 à L+5) avec cycle interne ; H-3 bruit relationnel dense (≥ 6 relations transversales, y compris entre chaîne pertinente et concurrente) ; H-4 forte densité (6 modificateurs distracteurs + 2 chaînes concurrentes + faits sans rapport) ; H-5 longueurs 6–8 (propres et avec un concurrent) ; H-6 domaine mixte (chaîne pertinente d'un domaine, concurrente de l'autre). PHYS et TEMP_NATIVE, 30 épisodes par cellule.
- **Non-régression (anciens problèmes)** : TEMPORAL_RELWORDS S1 et jeu complet, IID physique, G-1 aux longueurs 1–5 (jeux d'origine inchangés).
- Disjonction par signature vérifiée par tests JUnit entre entraînement (toutes graines), validation, test G, test H.

## 5. Contrainte d'invariance
Paires construites à partir d'épisodes de CHAÎNE de l'entraînement (profondeur 1) avec correspondance EXPLICITE entre nœuds candidats :
- **P1 distracteurs** : mêmes faits + faits sans relation pertinente (valeurs d'autres sujets, modificateurs non liés) — solution préservée ; nœuds ajoutés non appariés.
- **P2 identifiants permutés** : jetons de sujet échangés dans leur classe — solution préservée ; appariement identité.
- **P3 relation modifiée** : relation pertinente supprimée ou chaîne réordonnée — la solution CHANGE : le partenaire reçoit sa PROPRE trace de référence (supervision classique) ; aucune cohérence n'est imposée avec le graphe de base.
Perte de cohérence (solution préservée, à chaque étape de la trace en forçage) : L_inv = Σ_t [ KL(sg(P_base) ‖ Q_partner) ] pour (i) la distribution de compétence, (ii) le pointeur A, (iii) le pointeur B (N0 inclus), où Q_partner est la distribution du partenaire projetée sur les candidats du graphe de base plus un SEAU « autres » qui regroupe la masse des candidats non appariés (le graphe de base y met 0), et sg = arrêt de gradient. Poids λ = 1,0. Aucune étiquette n'est donnée aux partenaires P1 et P2. Les transformations qui changent réellement les conséquences (P3) ne sont pas rendues invariantes.

## 6. Corpus à chaînes concurrentes (D, E)
500 sessions structurelles par graine, générées par GoalGenerator (graines de base 9 600 000+), STD, PHYS, longueurs 1 à 3 : plusieurs modificateurs disponibles (G-2a, G-2b), chaîne concurrente égale, plus courte, plus longue (G-3, G-4, G-5), chaînes interrompues (G-9), cycles non pertinents (G-7), plusieurs branches parasites (G-8). Hors corpus : relations transversales (G-6) et familles H.

## 7. Évaluation et critères
- **Graine réussie SS2** : (i) test G : arrêt exact ≥ 0,80 sur G-2a, G-2b, G-3, G-4, G-5, G-7, G-8, G-9 en PHYS ET TEMP_NATIVE ; e2e ≥ 0,95 sur G-1 aux longueurs 1–5 ; (ii) test H : arrêt exact ≥ 0,70 sur chacune de H-1..H-6 ; (iii) non-régression : S1 ≥ 0,90, IID physique ≥ 0,97.
- **Bras fiable** : taux SS2 ≥ 0,8 ET aucune graine avec arrêt exact moyen sur test G < 0,5.
- **Variabilité** : score structurel par graine (moyenne G-2a..G-9), écart-type et étendue inter-graines, indice de bimodalité = part des graines hors [0,2 ; 0,8], intervalle de Wilson du taux, test exact de Fisher bilatéral entre bras (réussites par paires), corrélation de Spearman validation↔test.
- Mesures séparées : taux de graines SS2, continuation inutile, arrêt prématuré, sélection de branche, e2e, robustesse NEWID / TOPO, résistance aux distracteurs (G-2, H-4), sensibilité aux relations causales (contrefactuels), généralisation 1–5 (et 6–8 : H-5), non-régression.
- **Hypothèses** : H-R1 : taux(C) ≥ taux(B2) + 0,3 ET Fisher p < 0,05 ; H-R2 idem pour D ; H-R3 : taux(E) ≥ max(C, D) ET ≥ 0,8 ET écart-type ≤ 0,15 ; H-R4 : taux SS2 (incluant H) cohérent avec celui sur G seul (écart ≤ 0,2) ; H-R5 : C meilleur que B2×3 et que C′ avec p < 0,05 ; H-R6 : Spearman ≥ 0,7 entre validation (familles G) et score sur familles H.
- Aucun seuil modifié après observation ; chaque bras entraîné une fois (10 graines) ; un échec est rapporté avec sa cause probable.

## 8. Phase 6 (interface de noyau conceptuel partagé — AUCUNE fusion)
Livrable : une interface Java `ConceptualCore` décrivant ce que les modèles RCRN et CEST partagent (encodeur, compositeur, réificateur, graphe, attention, moteur de zoom, a priori de focale) et des adaptateurs en LECTURE sur `CestModel` et `RcrnModel`, sans changer de comportement, de nom de paramètre ni d'ordre de tirage ; tests de parité (modèles sauvegardés rechargés → décisions identiques). Le document explique comment préserver les modèles déjà entraînés. Toute fusion fait l'objet d'une décision et d'une validation distinctes.

## 9. Limites déclarées d'avance
Monde synthétique ; ontologie fournie à la main ; 10 graines (puissance limitée : on détecte 8/10 contre 2/10, pas des écarts fins) ; familles H inédites mais produites par le même générateur de graphes ; relations de séquence AFTER seulement ; un seul poids λ et une seule part structurelle (sensibilité descriptive après coup) ; régime principal (IID, COMPOSITIONAL, NESTED) non rejoué.
