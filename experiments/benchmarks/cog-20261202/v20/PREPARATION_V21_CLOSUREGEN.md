# PRÉPARATION V21 — CLOSURE-GEN : un composé TREE est-il consommable par d'autres mécanismes ? (2026-12-08, 2 h)
**Préparation seulement.** Rien n'est implémenté, gelé ni lancé. Ce document répond à la directive « Préservation des expériences… », §1. Il est écrit après le verdict de CLOSURE/STAB : critère de fermeture satisfait par D, DF et DS (`REPORT_V21_HCMT_CLOSURE.md`).

## 1. Question
Une représentation composée c = TREE(a, b), de fonction h = g∘f, peut-elle être **consommée comme une unité ordinaire** par des mécanismes autres que TREE ? Chaque consommateur est testé dans une situation où la réponse ne passe pas par TREE.

| Consommateur | Situation où il détermine la réponse | Statut dans HCMT |
|---|---|---|
| TREE | COMP | fait : CLOSURE/STAB (réutilisation hors contexte, en position de feuille) |
| attention conceptuelle | **CTX** : candidat partageant avec la sonde p l'attribut du contexte c. Sans TREE, la réponse de H5 ne baisse que de 0,013 (JOINT 0) | disponible |
| lecture associative REL / attention | **ASSOC** : valeur associée à la clé de même fonction que la requête. Sans TREE : −0,007 | disponible (H5) |
| prédicteur conceptuel | Pred_k après l'unité k (InfoNCE, cible EMA) | disponible (H5) ; utilité non démontrée |
| niveau supérieur | une tâche où le niveau 2 est nécessaire | **pas d'instrument à ce jour** |

Les composés de deux mots restent dans les 12 fonctions affines de Z6 : le groupe est fermé sous la composition. Tout composé a donc une fonction h possédant des attributs (CTX) et pouvant correspondre à une clé (ASSOC). L'oracle symbolique reste défini.

## 2. Modèles
- Le composé doit être produit par le TREE **du même modèle** que le consommateur. Il faut donc un modèle entraîné **conjointement** sur COMP, CTX et ASSOC.
- Ce sont les modèles de **J0**, à geler avec le plat apparié (`NOTE_V21_JOINT0_APPARIEMENT_ET_SUITE.md`).
- CLOSURE-GEN est alors un **diagnostic sur points de contrôle**, sans campagne d'entraînement supplémentaire.
- Pas de transplantation entre modèles dans un premier temps.
- Architectures :
  - H5+local (principale) ;
  - variante `+selfc` sans attention entre unités : contrôle du consommateur « attention conceptuelle », où la fermeture CTX doit échouer si l'attention est le consommateur ;
  - variante sans lecture associative (intervention `noAssoc`) pour ASSOC.

## 3. Mesure : consommateur commun, transplantation causale
- **Site d'injection commun** : la ligne E de l'unité visée, au niveau 0, la même pour unité élémentaire et composé (`Interv.ovLevel/ovIdx/ovRow`).
  - CTX : la sonde p, ou un candidat u_j.
  - ASSOC : la requête kq, ou une clé k.
- **Vecteurs injectés V**, avec leur fonction h :

| V | Rôle | Réponse attendue |
|---|---|---|
| unité réelle de fonction h (E moyen d'un mot) | plafond élémentaire | oracle(h) |
| composé TREE(a, b), paire d'un **autre** épisode, g∘f = h | mesure principale | oracle(h) |
| composé de profondeur 2 | secondaire | oracle(h) |
| **constituant seul** : a ou b | contrôle de raccourci | oracle(f) ou oracle(g) |
| vecteur aléatoire de même norme | contrôle | réponse inchangée rapportée |

- Seules les substitutions **discriminantes** comptent : oracle(h) ≠ réponse d'origine, et oracle(h) ≠ oracle(f) et ≠ oracle(g). Un modèle constant ou un modèle qui lit un constituant obtient alors 0.
- **Isolement de TREE**, deux niveaux :
  1. par construction de l'instrument, la réponse attendue de CTX et d'ASSOC ne dépend d'aucune composition ;
  2. par intervention, chaque mesure est répétée avec `noTree`, qui retire la contribution de TREE à la réponse. Le critère porte sur la version **sans TREE** ; la version avec TREE est rapportée.
- **Prédicteur** : cosinus entre Pred_k après le composé et Pred_k après une unité réelle de même fonction, comparé à une unité réelle d'une autre fonction. Rapporté sans critère tant que l'utilité du prédicteur n'est pas démontrée (CPRED).
- **Niveau supérieur** : non évaluable sans instrument. Ne sera pas revendiqué.

## 4. Décodabilité contre utilisation
- Sonde linéaire de fonction entraînée sur les unités réelles, appliquée aux composés : rapportée séparément.
- **L'échec d'une sonde linéaire n'est pas une preuve d'absence d'information.** Dans CLOSURE, SE/SES ont une sonde de pente à 0,63–0,72 alors que la fonction est conservée.
- Seules les transplantations comptent pour un verdict d'utilisation.

## 5. Critères envisagés (à geler)
Par consommateur et par exécution, sur la version **sans TREE** :
- composé ≥ 0,80 ;
- ≥ unité réelle − 0,10 ;
- ≥ constant + 0,30 ;
- constituant seul ≤ 0,30.

Un consommateur est satisfait dans ≥ 5/6 exécutions, pour les mondes 1–3 × graines 1–2 des modèles J0.

**Fermeture générale** (au sens de cet instrument) : TREE + attention conceptuelle (CTX) + lecture associative (ASSOC). Le prédicteur et le niveau supérieur sont rapportés ou non évaluables.

**Contrôle de spécificité** : avec `+selfc` (sans attention entre unités), la fermeture CTX doit chuter. Sinon, le consommateur n'est pas l'attention.

## 6. Travail restant
1. J0 (gel propre, plat apparié).
2. `HcmtClosureGen` :
   - receveurs CTX et ASSOC, oracles symboliques à partir de `attr` et des paires ;
   - contrôle « constituant seul » ;
   - option `noTree` ;
   - tests : oracle cohérent, modèle constant et modèle « constituant » à 0, auto-transplantation nulle.
3. Préenregistrement CLOSURE-GEN, puis exécution sur les points de contrôle.

Rien n'est lancé avant l'analyse complète de MLC-S2 A4 ni sans décision sur J0.
