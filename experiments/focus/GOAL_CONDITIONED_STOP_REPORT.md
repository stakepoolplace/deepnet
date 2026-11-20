# Sélection et arrêt du raisonnement conditionnés par l'objectif — rapport

Cadre et critères : `GOAL_CONDITIONED_STOP_PREREGISTRATION.md` (commité AVANT toute modification entraînable). Diagnostic : `STOP_DIAGNOSTIC.md`. Banc : `GOAL_BENCHMARK_README.md`. Tableaux complets : `GOAL_BENCHMARK_RESULTS_ABCD.md` (condition standard), `GOAL_BENCHMARK_RESULTS_NEWID_TOPO.md` (identifiants et topologies inédits ; résultats bruts dans `experiments/runs/goal` et `goal_NEWID_TOPO`). Anciens résultats, seuils et CEST-15 (0,50, rouge : 0,375) INCHANGÉS. Travail réparti sur trois agents d'infrastructure (diagnostic, banc d'essai, variantes B et C) dans des worktrees séparés ; entraînements et évaluations lourds exécutés par le chef de projet, un seul à la fois. 98 tests JUnit verts sauf CEST-15 d'acceptation.

## 1. Résultat principal en une phrase
Une variante entraînée (B, graine 3) **apprend à poursuivre uniquement quand la prochaine relation relie l'accumulateur à l'objectif** — arrêt exact 100 % avec distracteurs, chaînes concurrentes plus courtes, plus longues ou égales, cycles, branches parasites et relation supprimée, y compris avec des IDENTIFIANTS et des TOPOLOGIES inédits ; mais **2 graines sur 3 retombent dans le comportement de la référence A (0 %)** : le critère central n'est PAS démontré de façon fiable.

## 2. Diagnostic (qu'est-ce qui commande l'arrêt ?)
- **Z0RW-D** : la décision CONTINUER/TERMINER est commandée par le compte global de modificateurs non consommés ayant une arête de séquence (`pending`), de façon saturante (présence ≥ 1). Ignorés : distance, arête ABOUT, relation transversale, atteignabilité par AFTER, appartenance à la chaîne. Le résumé structurel seul reproduit le comportement du modèle complet, échecs compris.
- **Preuve de suffisance (oracle, sans réentraînement)** : remplacer ce seul compte global par le compte des modificateurs ATTEIGNABLES depuis l'accumulateur ramène la continuation inutile de 100 % à 0 % (S-4, S-5, S-6, S-8 ; 50 % à 0 % pour CF-4) sur les 3 graines en PHYS. L'information pertinente suffit ; elle n'est simplement pas ce que le modèle appris utilise.
- **Z0RW** (sans corpus à distracteurs) : mécanisme différent, redondant (contexte du zoom + contenu `pooled`) : un modificateur isolé non consommé fait CONTINUER (0,97–1,00), un fait ordinaire est ignoré (0,00) : le TYPE du fait restant, pas la structure.
- Limites : l'oracle prouve la suffisance, pas qu'un modèle réentraîné avec ce compteur généraliserait ; ablations à zéro hors distribution ; F4 (atteignabilité) et F5 (contribution) confondus par construction ; Z2RW non évalué.

## 3. Variantes (même corpus physique à une seule transformation, mêmes données, 24 epochs, n = 500, 3 graines)
| | A Z0RW | B Z0RW-GA | C Z0RW-JS | D Z0RW-GAJS |
|---|---|---|---|---|
| mécanisme | référence | `pooled` = attention relationnelle focalisée depuis l'objectif (a priori log(ρ+ε), N0 récipiendaire), comptes globaux retirés | A choisi sans compétence ; UN pointeur choisit transitions ∪ STOP (N0) ; compétence déduite de B sous masque d'arité (dérivé du registre de compétences) ; comptes globaux retirés | B + C |
| paramètres | 143 247 | +3 105 | +6 240 | +9 345 |
D a été entraînée parce que la règle pré-enregistrée était satisfaite (gain moyen sur G-3 : B +32 points, C +24, portés chacun par une graine ; seuil +20).

## 4. Résultats (banc réservé, graines ≥ 9 400 000, 100 épisodes par cellule, condition standard)
Bout-en-bout, famille G-3 (deux chaînes concurrentes de même longueur), par graine (PHYS / TEMP_NATIVE) :
| | graine 1 | graine 2 | graine 3 |
|---|---|---|---|
| A | 1 / 5 | 1 / 5 | 1 / 5 |
| **B** | 1 / 5 | 1 / 5 | **100 / 100** |
| C | 1 / 5 | 46 / 80 | 0 / 28 |
| D | 1 / 5 | 1 / 49 | 1 / **100** |
Les graines 1 et 2 de B et la graine 1 de C et de D sont STRICTEMENT identiques à A (mêmes chiffres sur toutes les familles). Moyennes (min–max) sur toutes les familles/longueurs : e2e A 23 (23–24), B 49 (24–99), C 38 (24–65), D 42 (24–60) ; continuation inutile A 68, B 46 (0–69), C 43, D 49 ; **arrêt prématuré 0 % pour toutes**.
- **B, graine 3** : 100 % sur G-1..G-10 dans les deux domaines (G-6, relations transversales : 92–94 %), y compris G-9 (relation essentielle supprimée : arrêt à la rupture 100 %).
- **Robustesse à l'inédit (A, B, D)** : la réussite de B (graine 3) tient à l'identique avec **identifiants NEW** (jetons jamais vus en raisonnement), **topologies inédites** et **les deux** : 100 % partout (G-6 : 85–93 %). D (graine 3) réussit en TEMP_NATIVE (100 %) mais **échoue en PHYS (0–4 %)** : réussite dépendante du domaine.
- **C** : l'arrêt est correct à 100 % en forçage mais la continuation inutile persiste en déroulement libre (28–83 %) ; et C **dégrade les chaînes propres** (G-1 : 88 %, opération 94 %).
- **Dépendance causale aux relations (toutes les variantes entraînées)** : permuter les relations → B conforme à la NOUVELLE structure 100 %, accord avec l'ancienne sélection 0 % ; ajouter des concepts sans relation pertinente → conclusion stable 100 % ; permuter les identités → accord de la trace 100 % (B), 91 % (C), 84 % (D).
- **Séparation oracle/réseau** : 16 tests ; aucune fuite : une trace de référence absurde ne change aucune décision en déroulement libre ; l'exécuteur n'exécute que l'opération choisie par le réseau. Réserve : le graphe relationnel (ABOUT, AFTER) est une entrée construite par du code Java, et le compte `pending` y est corrélé à l'arrêt.

## 5. Critères pré-enregistrés (moyennes sur 3 graines)
| critère | B | C | D |
|---|---|---|---|
| CS1 continuation inutile ≤ 0,10 (G-2..G-5, G-7, G-8) | NON (≈ 0,43–0,67, min 0) | NON | NON |
| CS2 arrêt prématuré ≤ 0,05 | **OUI (0 %)** | OUI | OUI |
| CS3 e2e ≥ 0,80 (G-1 par longueur) et ≥ 0,70 (G-2..G-5, G-7, G-8, G-10) | NON (G-2..G-8 : 33–43 %) | NON | NON |
| CS4 arrêt à la rupture ≥ 0,70 (G-9) | NON (33 %) | NON | NON |
| CS5 dépendance causale (permutation ≥ 0,80 / ≤ 0,30 ; identifiants inédits ≥ 0,90 ; ajout ≥ 0,95) | **OUI** | OUI (identifiants 91 %) | NON (identifiants 84 %) |
| CS6 non-régression (G-1 ≥ A − 0,05 ; S1 ≥ 0,90 ; IID physique ≥ 0,97) | **OUI** | NON (G-1 88 %) | OUI |
| CS7 séparation oracle/réseau | **OUI** | OUI | OUI |
**Hypothèse centrale : NON soutenue sur les moyennes** (CS1, CS3, CS4 échouent pour les trois variantes) ; **non rejetée** au sens du critère de rejet (continuation inutile moyenne sur chaînes concurrentes ≈ 0,43 < 0,50) ; « net » (intervalles min–max disjoints de A) : non. Elle est **démontrée comme possible** par une instance (B, graine 3) sous identifiants et topologies inédits.

## 6. Interprétation et ce qui n'est pas établi
- Le corpus à une seule transformation **sous-détermine** la règle d'arrêt : « un modificateur reste » et « un successeur pertinent existe » coïncident dans les données. B et D offrent le moyen d'apprendre la règle relationnelle ; l'entraînement la trouve ou non selon la graine (1/3 pour B). **Non vérifié** : pourquoi. Le poids appris de l'a priori structurel (`beta`) reste ≈ 1 dans TOUS les modèles, y compris celui qui réussit : ce n'est pas le facteur discriminant. Hypothèse non testée : l'influence du contenu (non bornée) l'emporte sur l'a priori borné log(ρ+ε) dans les graines qui échouent.
- Pas de synergie B + C : D n'est pas meilleure que B seule.
- C améliore ponctuellement (graine 2) mais dégrade les chaînes propres et l'opération.
- Non réalisés : corpus enrichi de distracteurs pour B/C/D (§ 5 du pré-enregistrement, étude secondaire) ; régime principal (IID, COMPOSITIONAL, NESTED) pour B/C/D ; Z2RW dans le diagnostic ; plus de 3 graines.

## 7. Axes secondaires (non modifiés, à traiter séparément)
Réification (le vecteur réifié est inutile ou nuisible ; ses emplacements valeur/unité ne sont pas décodables) et représentation des unités (NESTED : MINUTES et HEURES sous la même abstraction). Leurs expériences viendront après validation de l'arrêt conditionné par l'objectif.

## 8. Suite proposée (nouveau pré-enregistrement requis)
1. **Forcer la pertinence par construction** : porte multiplicative / a priori non borné (ε → très petit ou β élevé fixé) pour que les nœuds hors de portée de l'objectif ne puissent pas être compensés par leur contenu ; tester si la graine devient indifférente (≥ 10 graines).
2. **Sélection de modèle sans fuite** sur une validation contenant des distracteurs et chaînes concurrentes (jamais le test), pour séparer « le mécanisme permet la solution » de « l'optimisation la trouve ».
3. Corpus d'entraînement avec chaînes concurrentes (étude secondaire) pour mesurer ce que l'architecture apporte SANS elles.
4. Entraîner un modèle avec le compteur d'atteignabilité de l'oracle comme entrée apprise, afin de tester si l'information suffisante est exploitée quand elle est fournie.
