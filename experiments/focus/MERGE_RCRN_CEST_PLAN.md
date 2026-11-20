# Plan de fusion RCRN / CEST (NON exécuté — attente de confirmation)

## 1. État réel
- Le « RCRN de base » n'est pas un modèle mais QUATRE : `RcrnModel` (raisonnement temporel + `TemporalReasoner`/`RecursiveReasoner`), `PlanningModel`, `ContextModel`, `KnowledgeModel`. Chacun construit son propre `ConceptEncoder` sur `WorldVocabulary` (55 lignes), ses propres attentions et têtes.
- CEST est un cinquième modèle, `CestModel` (+ `CestReasoner`, `ZoomBinding`), sur `CestVocabulary` (72 lignes, tokens et nombres 0..240), avec les moteurs `fr.rcrn.focus` (zoom), `fr.rcrn.context`, `fr.rcrn.skill`, `fr.rcrn.math`.
- Modules RÉELLEMENT partagés : `ConceptEncoder`, `ConceptComposer`, `ThoughtReifier`, `ConceptGraph`, `ContextualAttention`, l'autodiff, `Linear/Mlp`, `ModelTrainer`. Non partagés : vocabulaires, mondes générateurs, boucles de raisonnement, formats de sauvegarde (`ModelSerializer` contre `CestModelSerializer`), configurations (`RcrnConfig` contre `CestConfig`).
- Conséquence : « fusionner » ne veut rien dire sans choisir un niveau. La consigne CEST demandait de l'implémenter « sur le modèle existant » ; CEST a été réalisé comme pipeline séparé pour préserver les références (variantes A–D du benchmark d'origine).

## 2. Options
| option | contenu | coût | risque |
|---|---|---|---|
| **F1 — noyau commun** (recommandée) | extraire un `ConceptReasoningCore` (encodeur à vocabulaire UNION, compositeur, réificateur, graphe, attention, moteur de zoom, a priori de focale) ; `RcrnModel`/`PlanningModel`/`ContextModel`/`KnowledgeModel` et `CestModel` deviennent des têtes sur ce noyau | moyen | moyen : l'ordre des tirages aléatoires et des noms de paramètres doit être préservé pour que les modèles sauvegardés se rechargent à l'identique |
| F2 — modèle unique | un seul modèle, un seul raisonneur, tâches distinguées par l'objectif | élevé | élevé : tous les modèles à ré-entraîner, toutes les références invalidées |
| F3 — statu quo documenté | garder deux familles, partager par bibliothèque | nul | aucun, mais pas d'unification |

## 3. Étapes proposées pour F1 (chaque étape livrable et testable)
1. Inventaire par tests de parité : figer des décisions de référence (déjà existants : golden Z0RW, B, C ; à ajouter pour `RcrnModel`, `PlanningModel`, `ContextModel`, `KnowledgeModel`).
2. Vocabulaire union : un seul `ConceptEncoder` dont les entrées existantes gardent leurs indices ; ajout, jamais renumérotation (sinon tous les modèles sauvegardés sont invalides). Vérifier par test que les deux jeux de modèles se rechargent et décident à l'identique.
3. Extraire `ConceptReasoningCore` sans changer les noms de paramètres ni l'ordre des tirages ; migrer d'abord `CestModel`, puis `RcrnModel`.
4. Brancher le moteur de zoom et la lecture depuis l'objectif sur les quatre modèles du RCRN de base (optionnel, derrière des drapeaux, désactivés par défaut).
5. Un seul sérialiseur avec version de format et lecture des anciens formats.
6. Non-régression : la suite de tests complète, les benchmarks d'origine (temporel, planification, contexte, connaissance) et CEST (A–D, Z0RW…) rejoués sur les modèles existants, résultats attendus identiques à la décision près.
Risques majeurs : vocabulaires qui s'entrechoquent (jetons homonymes de sens différent), compétition de budgets de paramètres (un encodeur union est plus grand), perte de la possibilité de comparer à des références historiques.

## 4. Ce que je ne ferai pas sans confirmation
Toute opération qui invalide des modèles ou des résultats historiques (F2), ou qui renumérote des indices de vocabulaire.
