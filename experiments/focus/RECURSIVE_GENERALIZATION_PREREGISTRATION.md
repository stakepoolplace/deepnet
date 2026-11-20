# Pré-enregistrement — généralisation récursive, sélection relationnelle, réification et réutilisation

Rédigé le 2026-11-20 AVANT tout nouvel entraînement de ce protocole. État au moment de l'écriture : `fmain` (régime principal, code corrigé) en cours ; Z0RW-D (amendement 6) pas encore entraîné ; aucune des variantes B/C/V ci-dessous n'existe. Les résultats historiques, les amendements 1–6 de `PREREGISTRATION.md` et leurs seuils sont inchangés. CEST-15 garde son seuil 0,50.

## 0. Ordre d'exécution
1. Terminer `fmain` ; évaluer R1–R8 et CEST-15 (seuils originaux) ; exécuter Z0RW-D (amendement 6) ; rapporter. 2. Seulement ensuite : les expériences ci-dessous. Un seul entraînement à la fois sur un artefact donné ; aucune modification du code pendant qu'un entraînement utilise les classes compilées.

## 1. Ce que les variantes de la mission signifient dans l'architecture actuelle (explication avant ablation)
Dans Z0RW, le résultat d'une étape est (i) calculé par l'exécuteur, (ii) **réifié** en un nœud dont l'embedding est composé par le réseau (compositeur + réificateur, provenance `SKILL_RESULT`), (iii) **réécrit dans le graphe** : il hérite des relations de ce qu'il remplace (ABOUT, AFTER) et des jetons de l'accumulateur (sujet, prédicat, unité) ; les nœuds consommés quittent l'ensemble actif. Les DÉCISIONS ne lisent PAS l'embedding composé du résultat : elles lisent le vecteur partagé « fait » + les jetons hérités + les relations. Les variantes « A : référence » et « B : réification non réinjectée » de la mission ne sont donc pas séparables sans ablation. L'ablation minimale isole deux CANAUX de la pensée réifiée :
- **structure** (`resultStructure`) : relations ABOUT/AFTER héritées + jetons hérités ;
- **vecteur** (`resultVector`) : l'embedding composé κ du résultat, projeté et injecté (par une porte apprise, init 1) dans le vecteur de décision du nœud.
Variantes (même corpus, même budget, mêmes graines) :
| nom | structure | vecteur | correspond à |
|---|---|---|---|
| **A = Z0RW** | oui | non | référence (existante) |
| **B = Z0RW-N** | non | non | « conclusion calculée, représentation non réinjectée » |
| **C = Z0RW-SV** | oui | oui | « réification complète » |
| **V = Z0RW-V** | non | oui | suffisance du seul vecteur |
| **D = Z2RW** | oui | non | mémoire inter-épisodes (régime principal) ; **confondue avec l'émergence de focales** (Z2RW inclut aussi l'émergence ; signalé) |
Références pour les longueurs : Z0R (V3a), Z0 (v2), A_INITIAL, A+FI. Aucune variante n'a davantage de supervision ou de données qu'une autre (même corpus d'entraînement ; Z0RW-D est une variante de DONNÉES déclarée, comparée uniquement à Z0RW).

## 2. Données
- **TRAIN/VALIDATION** : `CestData` inchangé (régime physique seul n = 500 ; Z0RW-D : + 250 épisodes à modificateur distracteur, amendement 6 ; régime principal pour D). Une seule transformation relationnelle par épisode d'entraînement (profondeur 1).
- **TEST NOUVEAUX** (générateur `CestGenerator.chainFamily`, graines RÉSERVÉES 9 100 000 + k, jamais utilisées dans un diagnostic précédent) : 100 épisodes par cellule (domaine × longueur × famille), identiques pour toutes les variantes et graines d'entraînement ; tout épisode de signature présente dans le corpus d'entraînement d'une des graines 1–3 est régénéré. Domaines : **PHYS** (quantités), **TEMP_REL** (heures/durées, mots REL_PLUS/REL_MINUS), **TEMP_NATIVE** (mots AFTER_BY/BEFORE_BY). Longueurs 1 à 5. Valeurs bornées pour rester dans les plages de l'exécuteur ; opérations ADD/SUB (pas de MUL).
- **Aucun test n'est utilisé pour choisir un modèle, un seuil ou un hyperparamètre.**

## 3. Protocole A — longueur de chaîne (1 à 5), aucun traitement par longueur
Métriques, par longueur et par domaine, par graine : exactitude de bout en bout (déroulement libre) ; exactitude par étape (forçage : compétence, A, B, opération tous corrects) et chaque composante ; **décision CONTINUER/TERMINER** (compétence de calcul vs lecture) par indice d'étape ; nombre d'étapes exécutées (moyenne et égal au nombre attendu) ; **taux d'arrêt prématuré** (moins d'étapes de calcul que la trace de référence) ; **taux de continuation inutile** (plus, ou erreur d'exécution) ; **validité des dépendances** (chaque résultat dérive exactement de la paire d'opérandes de référence).
Critères pour **A = Z0RW** (moyennes 3 graines, chaînes propres sans distracteur) :
- **L1** : bout-en-bout ≥ 0,70 aux longueurs 1, 2, 3 et ≥ 0,50 aux longueurs 4 et 5, sur TEMP_REL, TEMP_NATIVE et PHYS (chacun).
- **L2 (récursion plutôt que spécialisation à 2 pas)** : décision CONTINUER/TERMINER ≥ 0,95 à chaque indice d'étape 1–5 ; et exactitude de décision aux indices 3–5 ≥ exactitude à l'indice 2 − 0,05.
- **L3 (contrôle négatif : le canal de réification est la cause)** : B (Z0RW-N), Z0 et A_INITIAL ont un bout-en-bout ≤ 0,30 à la longueur 3 ; si B égale A (écart ≤ 0,10), l'attribution à la réification structurée est REJETÉE.
- **Rejet de « récursion apprise »** : A < 0,50 à la longueur 3.

## 4. Protocole B — la sélection dépend des relations du graphe (familles S-1 à S-8)
Familles (longueurs mélangées 2 et 3 ; TEMP_NATIVE et PHYS rapportés séparément) : S-1 chaîne propre ; S-2 chaîne + 1 modificateur distracteur ; S-3 chaîne + plusieurs distracteurs sans lien avec l'objectif (modificateurs et faits de valeur) ; S-4 deux chaînes concurrentes (même forme, sujets différents ; l'objectif désigne une seule base) ; S-5 branche pertinente + branche incorrecte PLUS COURTE ; S-6 branche pertinente + branche incorrecte PLUS LONGUE ; S-7 relations transversales entre faits non liés (relation latérale sans valeur de séquence) ; S-8 cycles non pertinents (arêtes de séquence cycliques entre faits distracteurs).
Variantes évaluées : **Z0RW** et **Z0RW-D**. Critères :
- **S1** : e2e(S-1) ≥ 0,70.
- **S2 (Z0RW-D)** : e2e ≥ 0,60 sur chacune de S-2, S-3, S-4, S-5, S-6 ; taux de « branche incorrecte suivie » (B choisi dans l'autre chaîne ou dans un distracteur) ≤ 0,10.
- **S3 (hypothèse du raccourci, Z0RW sans corpus à distracteurs)** : prédiction e2e(S-2) ≤ 0,30. Si Z0RW ≥ 0,60 sur S-2, l'hypothèse du raccourci est REJETÉE.
- **S4 (Z0RW-D)** : e2e(S-7), e2e(S-8) ≥ e2e(S-1) − 0,10.
**Tests contrefactuels** (sur épisodes inédits, deux variantes ci-dessus, sans réentraînement) :
- **CF-1 permuter les identités sans changer les relations** (échange de jetons de même classe ontologique : événements, rôles, sujets physiques de même unité) : accord de la trace complète avec l'original ≥ 0,95.
- **CF-2 permuter les relations sans changer les concepts** (réordonner la chaîne) : sélection de B conforme à la NOUVELLE structure ≥ 0,80 ET accord avec la sélection d'origine ≤ 0,30.
- **CF-3 ajouter des concepts sans relation pertinente** : accord de la conclusion ≥ 0,95.
- **CF-4 supprimer une relation essentielle** (rupture de chaîne) : arrêt à la rupture (nombre d'étapes = étapes avant rupture) ≥ 0,70.

## 5. Protocole C — réification et réutilisation (modèles A, B, C, V ; épisodes TEMP_NATIVE et PHYS, longueurs 2 et 3)
- **Expérience A (réification, propriétés vérifiées sur tous les nœuds résultat)** : embedding fini, calculé par le réseau (variance inter-épisodes non nulle) ; **les emplacements NUM et UNIT sont décodables depuis l'embedding** (≥ 0,95) ; provenance (`SKILL_RESULT`, ≥ 1 source) et arêtes DERIVED_FROM présentes (100 %) ; structure relationnelle héritée (variantes à structure) ; récupérable par l'attention : masse du pointeur A sur le résultat à l'étape suivante ≥ 0,90 dans ≥ 0,95 des épisodes (forçage).
- **Expérience B (réutilisation)** : à l'étape suivante, A est le résultat de l'étape précédente (exactitude ≥ 0,95 pour A, C) — **ne suffit pas à prouver l'usage du vecteur** (voir C).
- **Expérience C (intervention causale, forçage par la trace de référence, aux étapes qui suivent la création du résultat)** : conditions NONE (contrôle), VEC_ZERO, VEC_RANDOM (représentation incompatible), STRUCT_REMOVE (retrait des relations et jetons hérités), STRUCT_SWAP (relations/jetons d'un AUTRE fait), BOTH (vecteur aléatoire + structure échangée), puis RESTAURATION (doit redonner EXACTEMENT les décisions du contrôle). Mesure : fraction d'épisodes dont au moins une décision (compétence, A, B, opération) change, et exactitude de bout en bout sous intervention.
  - **R-H1 (A, structure seule)** : STRUCT_* change ≥ 0,50 des épisodes ; VEC_* change ≤ 0,05 (le vecteur n'est pas câblé : contrôle de cohérence de l'outil).
  - **R-H2 (V, vecteur seul)** : e2e(longueur 2) ≥ 0,70 → le vecteur seul SUFFIT ; sinon il est insuffisant. VEC_RANDOM change ≥ 0,50 des épisodes.
  - **R-H3 (C, les deux canaux)** : rapporté (quel canal est utilisé) ; **pas de critère de réussite**.
  - **Rejet** : si VEC_* change < 0,05 des épisodes pour C ET V, l'embedding réifié n'est pas utilisé par les décisions : l'énoncé « les pensées réifiées sont utilisées comme vecteurs » est REJETÉ ; seule la réification structurelle est étayée.
- **Limite déclarée d'avance** : dans ces tâches, l'information portée par le vecteur (rôle, unité, valeur) est aussi portée par la structure héritée ; la NÉCESSITÉ du contenu vectoriel (tâche où seul le contenu du résultat détermine la décision suivante, p. ex. un résultat booléen qui commande l'opération) n'est PAS testée ici. Voir « limites ».

## 6. Protocole D — réutilisation entre épisodes (D = Z2RW, régime principal, jeu CONVENTION d'origine)
Poids strictement identiques avant/après chaque comparaison (somme des |différences| = 0). Conditions pour l'épisode de test : **M0** mémoire intacte (focale construite à la démonstration) ; **M1** mémoire désactivée ; **M2** mémoire contenant un concept NON pertinent (focale construite à partir d'un épisode de calcul explicite sans rapport avec la convention) ; **M3** relations modifiées (focale présente mais retirée de ses relations avec le graphe) ; **M4** contenu modifié (focale construite à la démonstration d'une convention OPPOSÉE). Épisodes de surface connue (TRAIN) et de surface différente (NEW) rapportés séparément.
- **M-H1** : M0 ≥ 0,85 ; M1 ≤ 0,60 ; M2 ≤ 0,60 ; M3 ≤ 0,60 ; M4 ≤ 0,30 (la décision suit le CONTENU de la focale rappelée). Poids identiques.
- **Rejet** : M2 ≥ 0,80 ou M3 ≥ 0,80 → le gain ne vient pas de la réutilisation du concept rappelé.

## 7. Budgets, graines, rapports
24 epochs, n = 500 (+ 250 pour Z0RW-D), lot 8, Adam 3e-3, anonymisation 0,5, 3 graines (1, 2, 3), 8 threads ; paramètres, temps d'entraînement et d'inférence rapportés. Résultats par graine, par longueur, par famille (moyenne et min–max) ; traces réelles de raisonnement jointes ; « net » seulement si les intervalles min–max ne se chevauchent pas. Aucun seuil n'est modifié après observation ; un échec est rapporté avec sa cause probable.

## 8. Limites déclarées d'avance
Monde synthétique ; ontologie fournie à la main ; 3 graines ; aucune tâche testant la NÉCESSITÉ du contenu vectoriel réifié ; D est confondue avec l'émergence de focales ; le moteur de zoom reste générique (aucune règle par domaine ou longueur) mais la liaison CEST décrit la structure des faits.
