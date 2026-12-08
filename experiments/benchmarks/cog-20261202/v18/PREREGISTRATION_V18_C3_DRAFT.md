# Préenregistrement v18 / C3 — objectif et sélection d'induction à langage constant (BROUILLON du 3 décembre 2026, NON GELÉ)

Statut : rédigé, **non implémenté, non gelé, aucune exécution**. L'implémentation, le gel sha256 et l'exécution attendent une décision explicite. Les graines C2 (`SALT="C2"`) sont diagnostiques ; C3 utilise `SALT="C3"` (nouvelles graines, dev uniquement, indices < 6). Validation et test intacts.

## 1. Hypothèse (issue du diagnostic post-hoc de C2, donc à confirmer indépendamment)
Le moteur v17 échoue avec perception correcte parce que (i) l'étiquette unique « l'entité cliquée répond » mélange des mécanismes (acteurs/jetons majoritaires, portes minoritaires) et (ii) la sélection MDL admet des conjonctions parasites (littéraux positionnels) quand il y a peu de positifs de porte. Elle prédit : à langage, perception, budget et données constants, un objectif/une sélection modifiés augmentent Q sur la tranche des portes sans nuire aux mondes minimaux.

## 2. Conditions (un seul facteur change ; langage L1, perception P1, EVAL_BUDGET total 150 000, N=400, mêmes flux)
- **I0** : moteur v17 (contrôle).
- **I2 (étages)** : STAGES = 6 (budget par étage = 150 000/6). Teste « la règle de porte apparaît plus tard ».
- **I3 (sélection validée)** : parmi les K=8 meilleures hypothèses MDL de chaque étage, choisir celle de meilleure log-vraisemblance **hors échantillon** (validation croisée 2 plis sur les seules données d'acquisition), départage par MDL ; élagage arrière des littéraux dont le retrait ne dégrade pas la vraisemblance hors échantillon. Aucune donnée de test, aucune tranche, aucun régime n'entre dans la sélection.
- **I4** : I2 + I3.
- **I5 (contrôle négatif)** : I3 avec plis mélangés aléatoirement par étiquette (sélection sans signal) : doit annuler le gain si le gain vient de la validation.
Ablations : I3 sans élagage ; I3 avec K=2. Langage, bibliothèque, planification, décision, seuils MDL des littéraux : inchangés. Aucun prédicat sémantique.

## 3. Données et métriques
Ensembles : EXU (tâches {1,2,4,6,8,12,16} × i ∈ {0,2,3,5}, 28 environnements) et SEQ non traité (nécessité non démontrée). Collecteur et protocole de C2 inchangés (3 graines d'entraînement, test indépendant ≤ 600, N ∈ {20, 50, 100, 200, 400}, expérience informative = événement unique). Mêmes tranches informatives (cellule générateur, tous niveaux), mêmes sous-tranches (régime `succ`, niveau), mêmes catégories (positifs/négatifs, TPR/TNR, couverture, rares, discriminantes, triviaux hors tranche). Unité = environnement ; IC95 % bootstrap 10 000. Évaluabilité : ≥ 5 positifs et ≥ 5 négatifs en test ; ≥ 12 environnements (≥ 3 pour sous-tranche de régime).
**Remplacements de mesures non discriminantes de C2** (définis avant exécution) : (a) généralisation = Q sur test aléatoire **seulement si** Q(test mixte) ≥ 0,70 (sinon non évaluable) ; (b) suffisance du langage = erreur minimale sur la tranche de toute règle à ≤ 2 littéraux du pool L1 sans littéraux de position (énumération exhaustive sur l'acquisition, évaluation en test) ; (c) mesure du bon attribut : part des règles contenant une égalité sur l'attribut d'appariement (liste de C2) et aucune sur le leurre.

## 4. Hypothèses et seuils
- **HC1** (effet de l'objectif) : max(I2, I3, I4) − I0 ≥ +0,10, IC > 0 à N=400 ; la meilleure condition est désignée **avant** l'analyse comme celle de plus faible coût de description (ordre : I3 < I2 < I4) pour éviter la sélection a posteriori ; toutes les conditions sont rapportées.
- **HC2** (fiabilité) : Q ≥ 0,85 dans ≥ 50 % des environnements évaluables pour la condition désignée ; écart-type entre graines médian ≤ 0,10 calculé hors prédictions constantes (celles-ci sont comptées comme échec).
- **HC3** (attribut) : part « attribut d'appariement seul » ≥ 0,70 et « leurre seul » ≤ 0,15.
- **HC4** (spécificité de la cause) : I5 − I0 ≤ +0,03 (si I3 gagne mais pas I5, le gain vient du signal de validation).
- **HC5** (courbe) : N* (plus petit N avec Q médian ≥ 0,85) rapporté ; critère : N* ≤ 200.
- **HC6** (non-nuisance) : LANG-01, 02, 10 (tests v17 satisfaits) restent satisfaits avec la condition désignée ; les autres LANG ne se dégradent pas de plus de 0,05 de Q.
- **HC7** (régimes) : Q(succ ≠ 0) rapporté ; sous-seuil de ≥ 0,80 non attendu (hors périmètre de la modification) ; sert à départager D/E par comparaison avec Rreg/Rmap recalculés sur les nouvelles graines.
Verdict d'évaluabilité distinct du verdict mécanique, comme en C2.

## 5. Critères d'arrêt
Si HC1 n'est pas atteinte : ne pas ajouter de variantes ; rapport négatif, puis traiter la cible (étiquette) ou les régimes dans un nouveau préenregistrement. Si HC1 est atteinte mais HC4 échoue, le gain n'est pas attribué à la validation. Pas d'élargissement du langage, pas de nouveau perceur, pas de modification de la planification.

## 6. Points d'attention avant gel
Coût de calcul de la validation croisée (×2–3 par induction) ; choix de K ; vérifier que I3 n'utilise jamais `truth` ; ajouter un test unitaire de non-fuite (la sélection donne le même résultat si les métadonnées du générateur sont supprimées).
