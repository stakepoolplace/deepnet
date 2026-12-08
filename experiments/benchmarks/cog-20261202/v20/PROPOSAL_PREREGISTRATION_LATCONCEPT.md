# V20 — PROPOSITION de préenregistrement indépendant : interaction entre regroupement conceptuel et réflexion continue (NON GELÉE, NON LANCÉE)

À valider avant tout entraînement principal. Ne relance aucune expérience suspendue ; C1–C4, cogd, split de test indépendant et jeux ARC réservés intacts. Le document fondateur est `ARCHITECTURE_CONCEPTUELLE_V20.md`.

## 0. Conditions préalables (portes)
P1. Le protocole COMP2 est terminé et rapporté. P2. Au moins un bras (plat ou CNet) est **évaluable** (seuils IID inchangés) sur une tâche qui exige le calcul intermédiaire ; sinon l'interaction n'est pas testable (non évaluable, aucun entraînement latent). P3. Les composants nouveaux (boucle de réflexion sur unités, mélange borné, contrôle à calcul égal, interventions) sont codés avec tests unitaires (formes, auto-intervention = identité, causalité, normes, gradients, absence de fuite) et validés avant gel.

## 1. Tâche minimale à besoin réel de calcul intermédiaire
Instrument principal `RelComp` (relation × opération ; oracle ; références validées), **partitions D1/D2 seulement**. Le calcul intermédiaire existe par construction : (1) comparer les valeurs de la propriété désignée par la relation (bits ρ = R(x,y), ρ' = R(y,x)) ; (2) appliquer l'opération (ID/NEG/SWP) à ces bits (diagnostic APPLY déjà maîtrisé par plat et CNet). Étapes intermédiaires supervisables (condition L1 uniquement) = les deux bits (jetons OK/FAIL). Une extension à chaînes d'opérations (NEG∘SWP) ou à d'autres tâches de l'addendum §11 exigerait un nouvel instrument validé (oracle, références, fuites) : hors de cette proposition.
Vérifications de non-superficialité (déjà acquises pour l'instrument) : référence « copie » 0,5 ; mémoriseur par cellule 0,5 sur cellules tenues à part ; raccourci « relation seule » < 0,5 ; oracle compositionnel et LR à opération partagée 1,00 (résolubilité/identifiabilité, non un comparateur équitable).

## 2. Conditions (addendum §9) — lot minimal
| Code | Architecture | Réflexion | Lancée dans le lot minimal ? |
|---|---|---|---|
| L0 | plat (3 couches) | décision directe | oui (référence ; = B_uni de COMP2) |
| L1 | plat | étapes intermédiaires **discrètes** (2 bits supervisés avant la réponse) | oui |
| L2 | plat | Soft Thinking linguistique (`LatTransformer.softThinking`) appliqué après L1 | non (hors distribution ; seulement si L1 évaluable ; inférence uniquement, comparé au même modèle sans réflexion) |
| L3 | plat | COCONUT (réinjection d'états, curriculum multi-étapes remplaçant les bits par des pensées) | oui |
| L4 | CNet (regroupement appris) | aucune | oui (= cnL4 de COMP2) |
| L5 | CNet | réflexion continue R-a au niveau des unités (n ∈ {0,1,2,4}) | oui |
| L6 | CNet | R-a + interactions entre niveaux (2 niveaux d'unités K1=4 → K2=2) | **non** (seulement si L5 montre un bénéfice séparé de L7) |
| L7 | contrôle à calcul comparable | mêmes passes supplémentaires **sans réinjection** (jetons/unités de pause, ou passes indépendantes) | oui, pour plat et CNet |
Plan factoriel pour l'hypothèse principale (interaction) : Architecture {plat, CNet} × Réflexion {aucune (n=0), calcul sans réinjection (L7), réinjection continue (L3 / L5)} sur 2 partitions (D1, D2) × 3 graines = 36 exécutions maximum, mêmes exemples uniques, mêmes mises à jour, mêmes paramètres (±5 %, flat5/projection éventuellement ajustés et consignés), calcul d'inférence égal à n égal (nombre de passes avant). Interaction = (CNet,réinjection − CNet,L7) − (plat,réinjection − plat,L7) ; seuil de séparation : min − max ≥ 0,05 sur la mesure primaire.

## 3. Profondeurs de réflexion
Fixes d'abord : n ∈ {0, 1, 2, 4} (8 seulement si 4 > 2 de façon séparée) ; appliquées **à l'entraînement** (profondeur fixe apprise) et, séparément, **à l'inférence** sur un modèle entraîné à une autre profondeur (distinction demandée : mécanisme appris vs appliqué). Mesures de saturation (gain marginal entre n successifs), de dégradation (n > n_train) et de dérive (norme, cosinus U_t/U_{t−1}, rang effectif). Un mécanisme d'arrêt appris (classifieur binaire sur l'état, ou entropie type Cold Stop) n'est envisagé qu'après que les profondeurs fixes montrent une dépendance utile à n ; hors du lot minimal. Aucune hypothèse que « plus long = meilleur ».

## 4. Mesures (séparer les phénomènes — aucune n'est déduite d'une autre)
1. Gain de performance : TRAIN/IID/CF_IID (apprentissage élémentaire) ; COMP/CF_COMP (composition).
2. Efficacité d'échantillonnage : exactitude en fonction des exemples uniques et des mises à jour (courbes).
3. Efficacité computationnelle : passes avant par réponse, FLOPs approchés ; gain vs L7.
4. Amélioration de la représentation : transplantation d'opération (critère COMP2 §4), rang effectif, séparation relation/opération par sonde **et** intervention.
5. Généralisation compositionnelle : COMP/CF_COMP par cellule (6 cellules) et par partition.
6. Mécanismes de raisonnement (exploratoire) : dépendance de la sortie à t (suppression d'une étape), qualité des états intermédiaires décodés (bits) : jamais interprétée sans intervention causale.
Évaluabilité IID inchangée (TRAIN ≥ 0,97, IID ≥ 0,95, CF_IID ≥ 0,90, TRAIN − IID ≤ 0,03). Une condition non évaluable n'a pas de lecture de composition.

## 5. Interventions causales (sur modèles évaluables) et contrôles
Neutralisation d'une unité/étape (remplacement par la moyenne de l'entraînement) ; substitution par une autre représentation (donneur d'une autre situation) ; permutation d'unités ; suppression d'une étape de réflexion ; réinjection d'un état provenant d'un autre exemple ; perturbation contrôlée de dimensions ; coupure de la communication entre niveaux (L6). **Contrôles** : (i) perturbation de même norme dans une direction aléatoire (distingue effet sémantique et simple perturbation numérique) ; (ii) donneur d'opération ID (le résultat doit rester) ; (iii) donneur de même relation/même opération (effet nul attendu) ; (iv) auto-intervention (identité, testée unitairement). Une sonde réussie sans effet de l'intervention ≠ utilisation de l'information ; l'inverse est rapporté tel quel.

## 6. Hypothèses falsifiables
H-int : le bénéfice de la réinjection continue est plus grand avec regroupement conceptuel qu'avec le plat (interaction > 0,05 séparée). H-calc : la réinjection continue dépasse le calcul supplémentaire sans réinjection (L7) à passes égales. H-lat : COCONUT (L3, avec curriculum) dépasse L1 (étapes discrètes) à exemples égaux. Réfutation : aucune séparation ≥ 0,05 sur la mesure primaire en 3 graines, ou résultats compatibles avec L7. Aucune de ces hypothèses ne porte sur l'émergence de concepts.

## 7. Budgets et critères d'arrêt (à figer avant)
Budget par exécution : exemples = celui de la condition la plus économe qui rend le plat ou CNet évaluable à profondeur 0, sinon pas de lancement ; plafond 450 000 exemples uniques, 2 partitions, 3 graines. Total maximum : 36 exécutions du plan factoriel ; L6, L2, arrêt appris, 8 étapes hors lot. **Arrêts** : (a) aucune condition évaluable à n=0 → non évaluable, arrêt ; (b) L3 s'effondre (norme non bornée, perte non finie) sur ≥ 2 graines → bilan, pas de variante ; (c) si L5 ≤ L7 + 0,05 sur la mesure primaire dans les 2 partitions → clôture du raisonnement continu conceptuel dans ce périmètre, sans série d'ajustements ; (d) aucune extension de budget non prévue ; jamais d'ajustement fondé sur C1–C4, le test ou les jeux réservés.

## 8. Ce que cette proposition ne teste pas
Mélange Soft Thinking sur concepts à vocabulaire (non défini), simulation d'état futur et actions (nécessite `SeqTrans`), profondeur variable apprise, apprentissage conjoint intégral, niveaux ≥ 3. Les composants de §9 de `ARCHITECTURE_CONCEPTUELLE_V20.md` sont à construire avec tests avant gel.
