# Préenregistrement v18 / C1 — isolation P, S, L sur environnements de développement (3 décembre 2026)

Statut des observations antérieures (exploratoires, non confirmatoires) : (i) `diag_p.py` : le perceur v17 coupe à la rangée 60 alors que la main occupe les rangées 56-61 ; les objets de taille 2 tenus en main sont tronqués (fidélité main/acteur de la forme 0,00-0,82 selon l'environnement, 1,00 avec coupe à 62) ; (ii) `diag_s.py`/`run_s2.py` : 0 conflit de représentation (état perçu + clic) sur 9 environnements de développement, états instantanés suffisants avec la main visible ; (iii) dans le générateur, `succ` change en cours d'environnement (tâche 06 : 0,0,1,1,1) et v17 le mesurait au niveau 0 seulement ; la tranche d'évaluation v17 (`gate_keys`) n'était définie que sur la disposition du niveau 0. La validation v17 n'est pas réutilisée comme preuve confirmatoire.

## Périmètre
Environnements : `cogd-<t>-<i>`, t ∈ {1,2,4,6,8,12}, i ∈ {0,2,3,5}, **menus « dev » réaffectés aux familles EXCH/UNLOCK2** par `devval.py` (graines de développement, jamais celles des indices 6-11). 24 environnements (EXCH pour tâches {1,2,6,8,12} avec i ∈ {0,3}, UNLOCK2 avec i ∈ {2,5} ; tâche 4 : menu PM). Garde : le code refuse tout indice ≥ 6. Jeux ARC réservés, split de test : non touchés. Aucune architecture nouvelle.

## Instrument
Un flux d'événements par environnement (joueur uniforme aléatoire sur les entités perçues, graine 1 pour l'entraînement, 2 pour le test ; R après GAME_OVER). Les **mêmes trames** sont perçues par chaque condition (mêmes transitions). Entraînement : 900 premiers événements uniques (état perçu v18, clic, 2 clics d'historique, niveau) ; test : jusqu'à 900 événements uniques du flux indépendant, absents de l'entraînement. Vérité (instrument, jamais donnée à un agent) lue dans le générateur : niveau, `succ` du niveau, cellule cliquée, rôle (cible conditionnelle = coffre/porte Unlock2, porte Exch ; sinon « autre »), résultat réel (progression +1 / pénalité).

**Tranche informative** (définie avant mesure) : clics sur cibles conditionnelles de **tous les niveaux** (via cellule générateur, non via la disposition du niveau 0). Métriques rapportées séparément : précision équilibrée Q sur la tranche (critère principal), TPR (ouvertures prédites), TNR (refus prédits), couverture (part de la tranche à prédiction définie), part d'événements triviaux hors tranche, Q sur tous les événements. Unité = environnement ; IC95 % bootstrap 10 000 sur les environnements.

## Famille de règles (énumération exhaustive, aucune recherche heuristique)
Règle « il existe Y en zone de main (rangée y ≥ 54) telle que a(X) = a(Y) », a ∈ {col, shp, w, h, n, shpn, shpr, ori, sz}, ouverture prédite si vrai. L'attribut a est choisi pour maximiser Q d'entraînement sur la tranche (**plafond de représentabilité à sélection privilégiée**, pas une capacité d'induction).

## Conditions (mêmes transitions, un seul facteur change à la fois)
- A : perceur v17 (coupe 60), niveaux poolés, règle ci-dessus.
- B : perceur v18 (coupe 62), niveaux poolés. B − A isole la perception (P).
- C : B, mais règle ajustée **séparément par régime** (groupe de niveaux de même `succ`, régime fourni par l'instrument) : mesure l'insuffisance de la représentation d'un état latent « régime » (S).
- D : C avec, pour les régimes `succ ≠ 0`, la relation « a(X) = f(a(Y)) » où f est une correspondance de valeurs apprise sur l'entraînement (valeur de Y → valeur la plus fréquente de X dans les ouvertures observées) : mesure l'expressivité (L). Aucun prédicat sémantique de mécanisme.
- E : transition réelle du générateur (contrôle positif de l'instrument ; Q = 1 par construction, ne démontre aucune capacité).

## Hypothèses et seuils
- H-P : parmi les environnements où au moins un niveau a un objet de main de taille 2 (clippé en v17 : fidélité de forme < 1 en A), B − A ≥ +0,10 (IC > 0) ; sur les autres, |B − A| ≤ 0,03.
- H-S : parmi les environnements à `succ` non constant, C − B ≥ +0,10 (IC > 0) ; sur `succ` constant, |C − B| ≤ 0,03.
- H-L : parmi les environnements ayant un régime `succ ≠ 0`, D − C ≥ +0,10 (IC > 0) ; ailleurs |D − C| ≤ 0,03.
- H-R : Q(D) ≥ 0,90 dans ≥ 70 % des environnements. Si réfutée, le résidu est non expliqué : il est rapporté par environnement (classé : mécanisme non représenté, ambiguïté, bruit d'échantillon) sans nouvelle hypothèse post hoc dans C1.
- Critère d'arrêt : si moins de 12 environnements ont une tranche évaluable (positifs et négatifs dans le test), l'expérience est rapportée comme sous-puissante.
- Aucun seuil n'est modifié après observation.
