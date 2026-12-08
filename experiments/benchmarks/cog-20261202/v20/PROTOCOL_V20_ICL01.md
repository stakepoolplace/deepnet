# Protocole ICL-01 (à valider avant exécution principale ; rien n'a été entraîné)

## Question
Un modèle séquentiel entraîné sur des instances DevGrid peut-il, **poids figés**, adapter son comportement à une instance inédite (rôles de formes inconnus) à partir des seules expériences placées dans son contexte, et ce gain provient-il du contenu pertinent du contexte (et non du format, de la longueur ou d'une trajectoire mémorisée) ?

## Étapes (préenregistrement séparé pour chacune)
**ICL-01a (niveau macro, REACH fourni par V19)** isole l'inférence des rôles : instances de monde dont les formes sont permutées ; le modèle choisit des macro-actions (REACH(forme), SAISIR/LÂCHER, compétences). **ICL-01b (niveau changements/primitif)** : seulement si ICL-01a montre de l'ICL ; teste l'apprentissage conjoint des primitives et des compétences. **ICL-02** : apprentissage conjoint contre séquentiel.

## Données
Instances d'entraînement : 2 000 mondes (permutations de formes tirées dans un pool de 60 ; positions/couleurs aléatoires) ; par instance : ≤ 5 tentatives de la même tâche. Test : 200 **instances inédites** (permutations absentes de l'entraînement, y compris des combinaisons de rôles absentes) avec nouvelles dispositions ; tâches : saisir ; allumer un plot ; (ICL-02 : ouvrir le portail = deux allumages). Origines (étiquetées) : expert ; agents V19 ; exploration aléatoire ; historiques à progression ; modèle lui-même (étape ultérieure).

## Conditions (poids figés à l'évaluation)
**A** agent V19 (C1 ; référence) ; **B** modèle sans historique contextuel ; **C** même modèle avec k démonstrations (k ∈ {1, 2, 3, 5}) ; **D** historiques de tentatives incluant échecs et corrections ; **E** D + récupération d'expériences d'**autres** instances par similarité de profil d'événements. Contrôles de contexte (appliqués à C et D) : **pertinent**, **aléatoire** (démonstrations d'une autre instance au hasard), **non pertinent** (instance ayant d'autres rôles), **contradictoire** (même instance, rôles échangés), **absent**. Contrôle de non-mémorisation : rejeu de trajectoire mémorisée. Contrôle de format : contexte de même longueur et même structure avec contenu mélangé. Modèles simples : MLP (B), MLP + agrégat (deep sets).

## Mesures
Succès à l'évaluation (instances inédites) ; adaptation sans modification des poids (courbe selon k et selon le nombre d'échecs en contexte) ; généralisation (permutations/rôles inédits) ; apprentissage à partir des échecs (D − C) ; sensibilité aux expériences non pertinentes/contradictoires ; coût de préentraînement (interactions et temps CPU) ; coût d'adaptation (jetons de contexte et interactions au test) ; coût total (jamais présenté comme une réduction du coût global si le préentraînement est plus coûteux que les interactions économisées) ; origine des données.

## Critères préenregistrés (propositions, à fixer avant exécution)
Validité : le plafond (contexte pertinent oracle) ≥ 0,9 et B (sans contexte) proche du hasard (≤ 1,5 × la probabilité d'un choix uniforme d'instance). **ICL démontré** seulement si, sur instances inédites : (i) C(pertinent) − C(absent) ≥ +0,30, (ii) C(pertinent) − max(C(aléatoire), C(non pertinent), C(format mélangé)) ≥ +0,30, (iii) C(contradictoire) < C(absent) (le contexte compte dans les deux sens) , (iv) la courbe croît avec k, (v) résultat obtenu à poids figés. Hypothèses séparées : D − C ≥ +0,10 (échecs utiles) ; E − D ≥ +0,10 lorsque k ≤ 1 (récupération utile). Joint contre séquentiel (ICL-02) : à données et budgets d'entraînement égaux, la maîtrise élémentaire après entraînement conjoint ≥ séquentiel + 0,10 et transfert aux combinaisons absentes ≥ +0,10.
Dimensionnement : 200 instances de test par condition (erreur type d'un succès moyen ≈ 0,035 ; différences appariées ≈ 0,05) ; effets ≥ 0,10 interprétables. Règle d'arrêt : si (i)–(iii) échouent à ICL-01a, ICL-01b/ICL-02 ne sont pas lancés.

## Faisabilité à mesurer avant tout engagement (étape 0, après accord)
Débit d'entraînement de `SequenceTransformer` sur 44–100 jetons (macro) puis ≈ 760 jetons (primitif) ; nombre d'instances traitables par heure CPU ; compilation Maven unique (jamais deux builds simultanés).
