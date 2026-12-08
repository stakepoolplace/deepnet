# PROTOCOLE V21 — HCMT REP-LOC : représentations locales, contextualisées, enrichies, à noyau stable (L0–L3) — préparation, 2026-12-07
**Non gelé, non lancé.** La directive interdit de lancer cette campagne avant les résultats du pilote 1 (`PREREGISTRATION_V21_HCMT_PILOT1.md`). Le gel se fera après lecture du pilote 1, avec budget fixé par la règle du protocole et sans toucher aux mondes de confirmation déjà utilisés autrement que prévu.

## 1. Question (directive §2 et §8)
Pourquoi TREE fonctionne-t-il sur les représentations locales de H3+local alors que les autres configurations échouent ? Une unité conceptuelle doit-elle posséder un **noyau fonctionnel relativement stable**, auquel s'ajoute une information contextuelle ?

## 2. Conditions (toutes : H3+local, unités fournies, COMP, TREE conservé, même budget ; seule l'**entrée de TREE** change)
| Code | `HcmtRun` | Entrée de TREE (une ligne par unité) | Paramètres |
|---|---|---|---|
| L0 | `H3+local` | E : vecteur de l'unité calculé sur son seul segment (local) | 184 998 |
| L1 | `H3+local+tC` | C : état conceptuel après attention causale entre unités (entièrement contextualisé) | 184 998 (identique : C existe déjà) |
| L1′ | `H3` | E calculé à partir des états de jetons **non locaux** (le préfixe entier contamine l'unité) | 184 998 |
| L2 | `H3+local+tEC` | lnc(E + W·C) : local enrichi par une projection contextuelle apprise | appariée à L0 par réduction de dff |
| L3 | `H3+local+tSK` | lnc(W_o [S ; K]) avec S = lnc(W_s C) (noyau), K = W_k C (contexte) ; **objectif de stabilité** : S d'une unité rapproché de la moyenne mobile détachée des S passés de la même **forme observable** (suite de jetons) | appariée à L0 par réduction de dff |

- L3 teste si un noyau stable peut être **appris** à partir de représentations contextualisées. Dans L0, la stabilité est imposée par construction (masque local).
- L'objectif de stabilité de L3 utilise la forme (jetons, observable) et les frontières fournies (privilégiées, comme tous les bras). Il ne fournit ni la fonction ni le synonyme.
- La correspondance de capacité est faite par `HcmtRun.make` (dff du bras ajusté pour égaler L0).

## 3. Mesures (`HcmtDiag2.repDiag`, `-Dhcmt.repdiag=true`, VAL COMP, 300 épisodes)
| Directive §2 | Mesure |
|---|---|
| identité fonctionnelle d'une unité dans plusieurs contextes | cos moyen entre vecteurs d'entrée de TREE du **même mot** dans des épisodes différents (`cos_meme_mot`) |
| interchangeabilité des unités équivalentes | cos entre synonymes (`cos_synonymes`) contre autres fonctions (`cos_autres`) ; cos à la même position après substitution par le synonyme ; réponse inchangée (SUBSTITUTION) |
| sensibilité aux propriétés fonctionnellement pertinentes | sondes linéaires (moitié/moitié) : fonction (12), pente (2), décalage (6) |
| contamination par les unités voisines | 1 − cos de l'unité j quand on remplace l'unité j−1 (`contamination_voisin`), rapporté à 1 − cos quand on remplace l'unité j elle-même (`changement_propre`) |
| stabilité après composition | cos(TREE(a, b), TREE(a, synonyme de b)) |
| compatibilité TREE ↔ niveau | une sonde de fonction entraînée sur les **unités** lit-elle la **fonction composée** g∘f dans TREE(a, b) (`sonde_unites_sur_TREE`) ? (le groupe affine de Z6 est clos : g∘f est l'une des 12 fonctions) ; référence : sonde entraînée sur les sorties de TREE (`sonde_TREE_sur_TREE`) |
Plus les mesures habituelles : VAL/TEST_COMBOS/TEST_STRUCT, interventions (sans TREE, neutralisation), effondrement.

Essai technique à l'initialisation (20 maj., monde 0) : L0 → cos même mot 1,000, contamination 0,000 (attendu par construction) ; L1 → 0,60 et 0,15 ; L2 → 0,77 et 0,07. Les mesures sont donc sensibles à la propriété visée.

## 4. Contrastes (à geler après le pilote 1)
- L1 − L0 et L1′ − L0 : coût de la contextualisation complète.
- L2 − L0 : bénéfice ou coût d'un enrichissement contextuel.
- L3 − L1 : un noyau stable **appris** restaure-t-il la composition perdue par la contextualisation ?
- L3 − L0 : le noyau appris égale-t-il le noyau construit ?
- Relations mesure ↔ performance (exploratoire) : cos_meme_mot, contamination et sonde_unites_sur_TREE comme prédicteurs de TEST_STRUCT.

## 5. Budget, plan, arrêts (propositions, à geler)
- Mondes 1–3 × 2 graines (comme le pilote 1), COMP, budget du pilote 1 (4 000) sauf si le pilote 1 en fixe un autre ; 6 bras × 6 = 36 exécutions (~3 h avec le PC de Gabin).
- Évaluabilité : L0 doit être évaluable (TRAIN ≥ 0,90) dans ≥ 4/6 exécutions, sinon campagne non évaluable.
- Critère de soutien : différence moyenne ≥ 0,10 et ≥ 5/6 paires dans le même sens, sur VAL et TEST_STRUCT.

## 6. Représentation à trois composantes (directive §8) — préparation
- **Implémenté et optionnel** : L3 sépare un noyau stable S et une composante contextuelle K (vecteurs distincts, puis recombinés par W_o). C'est la forme minimale « noyau + projection contextuelle ».
- **Rôle dans la composition courante** : non implémenté comme vecteur séparé. Proposition : le rôle d'une unité dans TREE est la position de son nœud dans l'arbre ; un plongement de rôle appris, fonction de la profondeur et du côté (gauche/droite), serait ajouté à l'entrée de `Tree.comp`. À implémenter seulement si L3 montre qu'un noyau stable aide (évaluation indépendante, directive §8).
- Aucune dimension sémantique n'est programmée : S et K ne sont contraints que par l'objectif de stabilité de forme et par la tâche.
- Compatibilité : TREE (entrée S/K → TREE inchangé) ✓ ; REL (l'attention conceptuelle voit E, inchangée ; S/K n'entrent que dans TREE) ✓ ; HLevel (option `legacyHLevel` : non combinée avec L3, à tester techniquement si nécessaire).
