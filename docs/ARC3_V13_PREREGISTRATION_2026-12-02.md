# Préenregistrement — expérience minimale d'isolation : qualité des concepts ou exploitation décisionnelle ? (2 décembre 2026)

Rédigé **avant** toute implémentation ou partie de cette expérience. Fait suite aux analyses `ANALYSIS_ERRORS.md` et `ANALYSIS_CONCEPTS.md`
(répertoire `experiments/benchmarks/cog-20261202/`). Aucun seuil de la phase 7 n'est modifié ; aucun jeu ni mécanisme déjà évalué n'est modifié.
Pas de passage à la phase 5 ni à ARC-AGI-3.

## Question et déficit visé
La validation v12 est négative (H1, H2, H3, H5, H7 réfutées, H4 réfutée avec ratio 1,00). Les analyses montrent deux défauts qui coexistent sans être
séparés : (a) **qualité** des concepts (fondations par leurres 47 %, 26 % de schémas exacts, égalité d'attribut inexprimable) ; (b) **exploitation** :
B et C n'ont aucun effet décisionnel par construction ; D n'agit que comme pénalité dans `CognitiveMap.best()` (choix parmi les actions non testées de
l'état courant), sans jamais viser l'état « enabler déjà activé ». **Principal déficit à isoler : quand l'agent possède un concept exact, la
décision peut-elle l'exploiter ?** Hypothèse nulle : non, le goulot est l'interface de décision.

## Mécanisme testé (extension minimale, aucun concept codé)
**M13-X, intervention guidée par un schéma** : si un schéma fiable A→B est connu, qu'un objet de rôle B n'a pas encore répondu et qu'un objet de
rôle A n'a pas encore répondu dans la vie courante, l'agent planifie les deux clics (A puis B) via la file de plan existante ; une paire n'est tentée
qu'une fois par vie. Aucune règle propre à un jeu : le plan est déduit des schémas, appris ou injectés.
**Injection d'oracle** (diagnostic, jamais utilisé en évaluation de l'agent) : un fichier de concepts au format du registre (`ARC_CONCEPT_STORE`)
contenant les schémas exacts clé→porte de tous les niveaux de l'environnement, construits à partir du générateur (`truth` : paires vraies par niveau).

## Données
Environnements de validation COG `cogc-NN-6..8` dont **tous les modules sont de type KEY** (liste figée par le script `truth`, 5 graines) ; ces
environnements sont ceux où la précédence A→B est le levier du schéma. Ablation : mêmes environnements sans oracle. Déjà connu en v9 : 26,3 actions
par niveau (optimum 10,5, balayage sans mémoire 17,9).

## Conditions (mêmes graines, mêmes budgets)
A = `v9` ; D = `v12-d` (crochet actuel, concepts appris) ; D-oracle = `v12-d` + fichier oracle ; X = `v13-x` (M13-X, concepts appris) ; X-oracle = `v13-x` + fichier oracle.

## Hypothèses et seuils (fixés avant mesure ; actions par niveau, moyennes par environnement, IC95 % bootstrap apparié sur environnements × graines)
- **H-a (crochet actuel)** : D-oracle réduit les actions par niveau d'au moins 15 % par rapport à A. Réfutée ⇒ le crochet de décision est le goulot (même avec des concepts exacts).
- **H-b (exploitation par plan)** : X-oracle ≤ 0,75 × A et IC de X-oracle − A < 0. Confirmée avec H-a réfutée ⇒ le défaut est l'interface de décision, pas la qualité.
- **H-c (concepts appris)** : X ≤ 0,90 × A, IC < 0. Réfutée avec H-b confirmée ⇒ le défaut est la qualité des concepts appris.
- **H-d (mesure de contrôle)** : en X-oracle, la précision des prédictions de concepts ≥ 0,95 (l'oracle est bien exact) ; sinon l'expérience est invalide.
- **H-e (non-régression)** : X ≥ 0,95 × A en niveaux gagnés (pas de dégradation par plans erronés).
Lecture prévue : (H-a ✗, H-b ✓, H-c ✓) → exploitation et qualité suffisantes ; (H-a ✗, H-b ✓, H-c ✗) → les deux défauts, l'exploitation est
corrigeable, la qualité est le prochain déficit ; (H-b ✗) → même un plan exact ne suffit pas : goulot ailleurs (exploration du graphe d'états, budget).
Critère d'invalidité : conditions X ou oracle sans aucun plan déclenché (`conceptPlans` = 0).
Décrits sans seuil : décisions (et non évaluations d'actions) modifiées par le concept ; coût de calcul ; actions par niveau par famille.
