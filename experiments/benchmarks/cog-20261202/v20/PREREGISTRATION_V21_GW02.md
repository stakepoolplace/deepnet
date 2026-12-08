# Préenregistrement V21 — GW-02 : diagnostic du blocage d'apprentissage de GW-01 (exploratoire, borné)

Statut : GW-01 reste **non évaluable** (aucun seuil modifié, étape B et prolongation à 300k non lancées). GW-02 est un protocole indépendant, limité à l'identification de la cause du blocage ; il ne remplace pas GW-01 et ne conclut rien sur la collaboration ou la généralisation.
Code : `Gw02`/`Gw02Test` (13 contrôles, `gw02/selftest-gw02.txt`), instrument et architectures de `Gw01` inchangés (G0 monolithique 5 couches ; G3 espace de travail compétitif, 2 cycles). Aucune cellule retenue à l'entraînement ; cellules retenues (op,s) ∈ {(0,1),(1,4)} évaluées à part.

## Hypothèses concurrentes (à distinguer)
H-E apprentissage des fonctions élémentaires (consultation f[s], g[s] ; combinaison) ; H-T transmission entre modules ; H-C composition ; H-A attribution du crédit ; H-O optimisation (plateau initial, pas) ; H-W limitation de l'espace de travail.

## Étape 0 — apprenabilité des fonctions élémentaires (lancée)
Tâches, même format de jetons que GW-01 : E1a LOOKF (A voit f, s donné, B et l'opération masqués → f[s]) ; E1b LOOKG ; E1c COMBINE (tables constantes = f[s], g[s] fournis ; (s, op) → réponse, oracle intermédiaire exact). Réseaux G0 et G3, graine 1, 20 000 exemples, lot 32, lr 1e-3. Critère « apprise » : TRAIN ≥ 0,97.
Lecture : E1a/E1b non apprises → difficulté élémentaire de consultation (H-E) ; E1c non apprise → difficulté de combinaison indépendante du transport (H-E/H-O) ; toutes apprises par G0 et/ou G3 → les fonctions élémentaires sont apprenables, le blocage de GW-01 vient de la composition/transmission/crédit/optimisation.

## Étape 1 — régimes sur la tâche complète (PRÉPARÉE, NON LANCÉE)
G0 et G3, 45 000 exemples, graine 1, mêmes mises à jour : FINAL (référence, réponse seule) ; ORACLE (f[s], g[s] fournis : tables constantes — non une capacité acquise) ; AUX (têtes auxiliaires f[s], g[s] sur les états de A/B, ou sur l'état final de G0 ; λ = 1) ; CURR (tables constantes → deux valeurs → arbitraires, tiers de budget chacun) ; PRE (préentraînement sur E1a/E1b/E1c pendant 1/3 puis tâche complète) ; PREFZ (idem, encodeurs gelés pendant le deuxième tiers) ; FINAL à lr 3e-4. Total 14 exécutions (7 par réseau), 4 en parallèle, aucune relance.
Critères de lecture (TRAIN ≥ 0,97 = « apprend ») : ORACLE apprend → combinaison et transport de (s, op) possibles, déficit en amont ; ORACLE échoue → H-C/H-T/H-O sans lien avec la consultation ; AUX apprend et FINAL non → attribution du crédit (H-A) ; AUX G3 − AUX G0 ≥ 0,10 → bénéfice modulaire distinct de celui de la supervision, sinon bénéfice de la supervision seule ; CURR apprend → plateau d'optimisation ; PRE/PREFZ apprennent → modules élémentaires réutilisables (fournis, non autonomes) ; lr 3e-4 apprend → H-O ; aucun n'apprend → H-W ou budget. Les normes de gradient par module (A, B, C, espace de travail, tête) sont consignées aux points d'évaluation (indicateur de crédit, non critère).
Arrêt : aucune extension de budget ; si ORACLE échoue pour G0 ET G3, les régimes AUX/CURR/PRE ne sont pas interprétés comme preuve d'apprenabilité de la tâche. Une éventuelle étape 2 (graines supplémentaires) nécessiterait un nouveau préenregistrement.
Limites : une graine ; une seule famille de tâches ; l'auxiliaire et l'oracle fournissent des fonctions intermédiaires exactes.
(Correction de comptage 16→14 avant toute observation de l'étape 1 ; l'étape 0 lancée avec les mêmes fichiers d'exécution.)
