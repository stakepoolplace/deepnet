# Architecture RCRN — état de référence du 28 novembre 2026

Ce document décrit le code effectif après consolidation, pas une architecture cognitive humaine démontrée. Pour l'historique et les mesures, lire [la passation de session](SESSION_HANDOFF_2026-11-28.md).

## 1. Architecture centrale et modules

Le propriétaire des représentations neuronales est [`RcrnModel`](../src/main/java/fr/rcrn/neural/RcrnModel.java). Son noyau comprend `ConceptEncoder`, `ConceptComposer`, `ThoughtReifier`, l'attention temporelle, le contrôleur temporel et l'évaluateur de pensées. `capabilities()` attache une seule fois des modules partageant l'encodeur, le compositeur et `ParamStore` :

| Module | Fonction | Statut |
| --- | --- | --- |
| `ContextAttentionModule` | Pertinence des concepts selon véhicule/contexte/but | Remplace l'ancien `ContextModel` autonome |
| `KnowledgeHeads` | Relations et conflits entre propositions composées | Remplace `KnowledgeModel` |
| `ActionPlanningModule` | Ancien scoreur neuronal d'actions | Remplace `PlanningModel` ; conservé pour les anciens benchmarks de capacités, pas comme contrôleur d'action de référence |
| `ContextEmergenceNetwork` | Proposition d'un contexte à partir des concepts actifs | Partagé, coordination non validée dans l'agent général |
| `SkillRegistry`, `SkillActivationNetwork`, `MathematicalOperationSelector` | Compétences typées et têtes de sélection | Primitives définies explicitement ; leur simple présence n'est pas un apprentissage de compétence nouvelle |
| `CtrlNet` | Contrôle récurrent et mémoire adressée | Paramètres attachables sous `control.` ; pilotes historiques conservés |
| `CestActionController` | Contrôleur d'actions typées C_RELATIONAL | Référence active pour l'interface de planification typée |

`ParamStore.scope()` produit une vue de paramètres de module ; les paramètres sont aussi enregistrés dans le store racine. L'optimisation d'un module partagé doit passer par le store racine. Les poids de la mémoire associative d'expériences ont un format et un apprentissage séparés.

`capabilities()` est paresseux pour préserver les anciennes architectures temporelles. Configurer les capacités avant la construction : changer `planningController` après qu'elles ont été attachées ne reconstruit pas le modèle.

```mermaid
flowchart TD
  Spec[Spécification structurée] --> R[RcrnModel : noyau partagé]
  L[Ollama : extraction candidate] --> Spec
  R --> O[RcrnAgent : croyances, buts, mémoire de travail]
  O <--> M[Mémoire épisodique, sémantique et procédurale]
  O --> B[Recherche bornée : problèmes ouverts]
  B --> F[Retour explicite de l'environnement]
  F --> O
  O --> D[Déduction sur observations courantes]
  D --> V[Vérificateur de preuves indépendant]
  R --> C[C_RELATIONAL : monde d'actions typées]
  C --> E[FILTERED : validation et simulation]
  R --> T[Raisonnement temporel hybride]
```

Ce diagramme ne signifie pas que la tête C remplace le planificateur ouvert ou que toutes les capacités ont reçu un entraînement conjoint.

## 2. Deux représentations d'actions, deux interfaces

### Problèmes ouverts

Packages `fr.rcrn.cognition.model`, `planning`, `runtime`, `memory` :

- `CognitiveProblem` contient des `Proposition(subject,predicate,object)`, buts, invariants et opérateurs fournis.
- `fr.rcrn.cognition.model.ActionSchema` accepte des variables `?x`, avec préconditions, ajouts/retraits, coût et risque.
- `BoundedPlanner` instancie et simule plusieurs suites sous des budgets explicites.
- `RcrnAgent` maintient croyances, provenance, contradictions, interruptions, candidats et retour d'exécution. Il remplace l'ancien `CognitiveAgent`.
- Le coût/la fiabilité observés, les épisodes et les procédures mémorisées influencent le choix. Les têtes neuronales de contrôle présentes dans le modèle ne pilotent pas automatiquement cette boucle.

Le cycle est : observer → sélectionner la mémoire de travail → rappeler → proposer/simuler → comparer → émettre une décision → recevoir un retour → vérifier/réviser → mémoriser. Un retour partiel ne permet pas de lancer une seconde action comme si la première était entièrement vérifiée.

### Monde d'actions typées

Packages `fr.rcrn.world`, `fr.rcrn.reasoning.LearnedActionPlanner` :

- `Fact(pred,args)` possède un nombre variable d'arguments ; ce n'est pas une `Proposition`.
- `fr.rcrn.world.ActionSchema` contient types de paramètres et motifs `$0`, `$1`, avec préconditions positives/négatives et effets.
- `PlanningWorld` fournit sept schémas fixes : ouvrir, fermer, prendre, déverrouiller, mettre dans, cuire, aller.
- `WorldState` représente un **état complet en monde clos** : l'absence d'un fait vaut faux.
- `PlanningWorld.typeOf()` accepte les entités connues et des noms explicites `ITEM:…`, `CONTAINER:…`, `PLACE:…`, `MODE:…`.

Ne pas convertir automatiquement des croyances partielles de l'agent ouvert en ce monde clos. Les deux classes `ActionSchema` et les deux classes `GroundAction` ne sont pas interchangeables.

## 3. Contrôleur retenu : C_RELATIONAL

La configuration de construction est `RcrnConfig.actionController(seed)` : d16, deux têtes d'attention, hidden32, capacité activée et profil relationnel C. Le benchmark instancie 76 779 paramètres au total, dont plusieurs modules non entraînés par ces pertes de planification.

La tête apprend des scores via :

1. une lecture par attention guidée par le but ;
2. des représentations d'entités par type et des liens d'égalité aux positions d'arguments ;
3. un décodage des arguments conditionné par le préfixe déjà choisi ;
4. une sortie STOP ;
5. une perte d'imitation et des préférences par paires entre actions optimales et alternatives.

Elle reçoit aussi des **caractéristiques calculées** : fractions de préconditions satisfaites, effets sur les buts, dépendances relâchées entre effets et préconditions remontées sur quatre tours. Les schémas sont fournis. Il s'agit d'un contrôleur hybride ; il n'a pas découvert la logique des actions à partir de données brutes.

Le profil C est désormais le seul chemin de calcul courant de `CestActionController`. Les anciennes métadonnées `planningLegacyActions=true` ou `planningRelational=false` sont reconnues au chargement mais refusées à l'inférence/entraînement courant. Les paramètres historiques restent inspectables ; les sources archivées permettent de rejouer A/B sans modifier le code actif. D utilisait la même architecture que C mais une autre recette de données : cette recette corrective a été retirée du runner courant.

### Exécution

`LearnedActionPlanner` expose trois modes du **même contrôleur**, pas trois modèles :

| Mode | Traitement | Rôle actuel |
| --- | --- | --- |
| `FILTERED` | Exclut les actions dont les préconditions ne sont pas satisfaites et STOP avant le but | Défaut de référence |
| `RAW` | Aucun masque externe ; proposition invalide, arrêt prématuré ou cycle = échec | Diagnostic d'ablation |
| `SEARCH` | Recherche bornée dont le coût dépend des scores appris, avec validation des successeurs | Diagnostic, pas imposé par défaut |

L'atteinte du but est vérifiée de façon calculée. La qualité du STOP neuronal a également un diagnostic séparé ; la réussite du plan n'en est pas une mesure complète. Un échec de recherche bornée ne constitue pas une preuve d'impossibilité.

`PlanningScenario.forInference()` construit les entrées sans BFS de référence. Le champ `referenceComputed` vaut faux, `optimalLength` reste inconnu et `solvable()` n'est pas disponible sans calcul de référence. L'inférence du contrôleur ne consulte pas d'action optimale ni de longueur de plan de référence.

### Poids de référence

[`config/action-controller.json`](../config/action-controller.json) pointe vers `experiments/models/rcrn_action_controller.json`, copie vérifiée du checkpoint **C, graine1**. La graine1 est une référence fixe, pas la meilleure graine sélectionnée sur les résultats de test. Les poids locaux sont ignorés par Git.

```bash
# Installer/restaurer la référence à partir de l'expérience locale conservée :
python3 scripts/select-action-controller.py

# Défauts : référence C, FILTERED ; aucune exécution dans un système externe :
scripts/rcrn.sh rcrn-action-plan \
  --file experiments/benchmarks/rcrn-actions-20261128/example.json

# Diagnostic explicite :
scripts/rcrn.sh rcrn-action-plan --file monde.json --mode RAW
```

`--model` et la propriété Java `rcrn.actionModel` permettent de choisir le fichier. Un fichier manquant/invalide produit une erreur ; le chemin typé ne remplace pas une sauvegarde manquante par des poids prétendument entraînés.

L'API `model.planActions(scenario)` choisit FILTERED avec 12 pas et 32 expansions. La surcharge avec `Mode` et `Config` sert aux diagnostics. L'entrée CLI `{domain,facts:[{pred,args}],goals:[{pred,args}]}` représente un monde de simulation complet. Aucune observation, mémoire ou sauvegarde de poids n'est écrite par cette commande.

## 4. Autres capacités conservées

### Temps

`RecursiveReasoner` utilise le noyau temporel RCRN et une recherche bornée de dérivations, avec vérification de dépendances. La reconnaissance des valeurs est neuronale. Par défaut, l'arithmétique des distributions d'heures est une convolution fixe sur 24 heures. Une réponse correcte ne prouve donc pas un apprentissage général de l'arithmétique.

### Déduction

`fr.rcrn.cognition.proof` contient un moteur Datalog monotone avec négation explicite, un moteur de sélection par dépendances du but et `ProofVerifier` indépendant. Les deux polarités du but sont examinées. `UNKNOWN` exige une clôture complète ; un budget épuisé donne `ABSTAIN`, sauf contradiction déjà prouvée. Une preuve n'est pas un certificat d'absence.

`RcrnAgent.deduce()` relit ses observations non contestées et vérifie les certificats. Il ne convertit pas les conclusions en observations et n'enregistre pas de retour d'action inventé. Le type `Proposition` de l'agent ne représente pas encore des observations négatives explicites ; `LogicalLiteral` du moteur logique, lui, le peut.

`ProofGuidanceMemory` ordonne les règles sans en supprimer. Ses modes NONE/EPISODIC/REPLAY appartiennent à une expérience de mémoire de preuves ; ils ne sont pas les variantes A/B/C/D du contrôleur d'actions.

### Langage et Ollama

Ollama extrait des spécifications candidates structurées. Les calculs, la recherche et les preuves du benchmark ne sont pas délégués au LLM. L'extraction réelle avait échoué sur deux essais avec un petit modèle local et avait été bloquée proprement : la compréhension générale du langage n'est pas établie.

### Références historiques

`CestModel`, ses configurations/raisonneurs et les pilotes `CtrlNet`/`DiagNet` restent utiles à la recherche et à la comparaison. Ils ne sont pas des alternatives sélectionnées automatiquement par l'entrée d'actions courante. Les anciens `ContextModel`, `PlanningModel`, `KnowledgeModel` autonomes ont été retirés au profit de modules partagés.

## 5. Persistance

`ModelSerializer` enregistre configuration, présence des capacités, noms/formes et valeurs des paramètres. Il reconstruit l'architecture avant validation des poids. Les valeurs non finies et les formes incompatibles sont rejetées. L'écriture utilise un temporaire puis un remplacement atomique lorsque le système de fichiers le permet.

| Élément | Enregistré ? |
| --- | --- |
| Poids/configuration du noyau et des têtes attachées | Oui |
| Épisodes, statistiques de coût/fiabilité, procédures, poids associatifs | Oui, fichier mémoire séparé |
| Moments Adam, compteur de pas, progression d'epoch, état du mélange aléatoire | Non |
| Transaction commune modèle + mémoire | Non |
| État d'exécution d'un agent en attente de retour | Pas un checkpoint complet de processus |

`rcrn-run` / `cognitive-run` recharge puis sauvegarde les poids du noyau, par défaut `experiments/models/rcrn_unified_v1.json`, et la mémoire séparée. Un modèle absent est explicitement **INITIALIZED**, pas entraîné automatiquement. `--model`, `--memory` et `--consolidate` contrôlent ces chemins/opérations. `rcrn-plan` charge sans écrire. Ce checkpoint général n'est pas le checkpoint de planification typée sélectionné ci-dessus.

Continuer un entraînement après rechargement réutilise les poids avec un optimiseur neuf ; une reprise numériquement identique n'est pas garantie.

## 6. Entraînements et archives

- `rcrn-action-benchmark NOUVEAU_REPERTOIRE` entraîne maintenant **C seulement**, trois graines, 12+4 epochs, 240 exemples/epoch. Les jeux sont déjà connus : ce sont des mesures de régression, pas une nouvelle confirmation indépendante.
- `scripts/replay-action-control-archive.sh NOUVEAU_REPERTOIRE` vérifie et compile les quatre sources figées de l'expérience A/B/C/D dans un temporaire puis lance le runner historique. Il ne remplace pas `target/classes`. `--check` vérifie seulement l'archive et sa compilation.
- `rcrn-benchmark NOUVEAU_REPERTOIRE` reste le benchmark multitâche du noyau partagé. Il ne faut pas confondre ses checkpoints et ceux entraînés sur la seule planification.
- `proofwriter-benchmark` conserve l'évaluation formelle des preuves.
- Les rapports/protocoles originaux restent inchangés. Les modèles d'expériences sont des archives ; la référence active est une copie vérifiée avec son manifeste.

Le sélecteur `scripts/select-action-controller.py EXPERIMENT` vérifie le rapport, l'intégrité du checkpoint C/seed1 et le profil avant installation. Une référence précédente différente est gardée dans `rcrn_action_controller.previous.json`. Le script ne choisit pas une graine selon les scores.

## 7. Invariants de validation

- Séparer apprentissage et test ; geler les poids pendant l'évaluation.
- Distinguer apprentissage neuronal, caractéristiques structurelles calculées, masquage de légalité et recherche.
- Ne jamais promouvoir une simulation, une extraction LLM ou une preuve au rang d'observation réelle sans le mécanisme d'acceptation approprié.
- Ne pas compter plusieurs graines sur les mêmes cas comme autant de nouveaux cas indépendants.
- Conserver les empreintes et les sources figées ; les fichiers d'expérience existants ne sont pas des destinations de nouvelle exécution.
- Une légalisation symbolique ne prouve pas que le réseau a appris les préconditions.

Les tests de sélection sont indiqués dans [AGENTS.md](../AGENTS.md). Le dépôt global contient aussi des réseaux historiques `RN/` et des expériences indépendantes ; l'architecture ci-dessus concerne `fr.rcrn`.
