# Préenregistrement — planification PDDL, moteur et architecture apprise (29 novembre 2026)

Rédigé **avant** toute nouvelle mesure de la phase 2 et avant tout entraînement de la phase 3.
Toute déviation ultérieure sera signalée explicitement comme telle dans le rapport.

## 0. Principe de séparation

- Une amélioration du moteur symbolique (grounding, index, heuristiques calculées, recherche) **n'est pas**
  une preuve d'amélioration cognitive du modèle neuronal. Les deux sont rapportées séparément.
- Les règles PDDL restent accessibles au moteur de transition (simulation exacte, validation des plans).
- Aucune règle spécifique à un benchmark ou à un domaine dans les mécanismes appris.
- Les résultats sont publiés même si les hypothèses sont réfutées.

## 1. Phase 1 — état du moteur (fait avant ce document)

- Grounding par atteignabilité (`Grounder`), index des opérateurs applicables (`Strips.applicableActions`).
- Équivalence vérifiée sur 90 instances d'entraînement des 10 domaines IPC 2023 : mêmes actions, même ordre,
  mêmes h_add/h_FF initiaux, mêmes opérateurs applicables sur 60 états par marche aléatoire ; 0 écart.
  Grounding ×34 plus rapide sur cet échantillon (0,58 s contre 19,7 s).
- h_FF rendu canonique (départage des supports par identifiant d'action) : sa valeur ne dépend plus de la numérotation des faits.
- Référence indépendante : Fast Downward release-24.06.1, alias `lama-first`.

## 2. Jeux de test (figés)

| Jeu | Contenu | Empreinte SHA-256 (noms + contenus) |
|---|---|---|
| HIST-180 | IPC 2023 Learning, `testing/{easy,medium,hard}`, 6 instances espacées par niveau et domaine (sélection `i*n/6` sur l'ordre lexicographique) | `379593fe4459d68461295cf8f652f279f7320999a4ace5bd2cd70a5ff67fc205` |
| NEW-180 | Même sélection sur un jeu régénéré avec les générateurs officiels, mêmes paramètres de taille, graines décalées de +777000 | `7141906d5d7ce0b1b1fd72c109b8d29e699356c7ca573a911a2edffe3122c58b` |
| NEW-900 | Totalité du jeu régénéré (réservé à la confirmation finale de la phase 3, non consulté avant) | `ba2e099d3a83bf1338db5ec7f4b7c906e366cccedfec9d20478608a1ff0eb666` |

HIST-180 est conservé comme comparaison historique ; il a déjà été observé et ne sert pas à conclure.
Entraînement et sélection : uniquement `training/easy` officiel.

## 3. Budgets identiques

- 30 s de temps réel par instance et par méthode (grounding exclu pour les méthodes Java, mesuré à part ; inclus pour Fast Downward, qui le rapporte séparément) ; limite de grounding Java 120 s / 300 000 actions.
- Mémoire : JVM 2 Go ; Fast Downward `--overall-memory-limit 2G`.
- Expansions : limite Java 10⁷ (le temps est la contrainte effective, comme pour Fast Downward).
- Un seul processus par méthode et par instance ; jamais plus de 4 processus simultanés.

## 4. Catégories d'issue (rapportées séparément)

`SOLVED` (plan validé par simulation exacte indépendante), `GROUND_FAIL` (temps ou taille de grounding),
`TIMEOUT`, `EXPANSION_LIMIT`, `EXHAUSTED` (frontière vide), `MEMORY`, `INVALID_PLAN` (doit rester à 0).

## 5. Méthodes de la phase 2

1. `FD-LAMA` : Fast Downward `lama-first` (référence externe).
2. `JAVA-LAMA` : notre recherche h_FF + opérateurs préférés.
3. `JAVA-WL` : heuristique WL hybride annotée apprise par classement, configuration choisie par une **règle prudente fixée ici** :
   la configuration apprise n'est retenue que si, sur 8 instances de validation (les 8 plus grandes de `training/easy`),
   elle résout strictement plus d'instances que `JAVA-LAMA`, ou autant avec au moins 10 % d'expansions en moins ; sinon `JAVA-LAMA`.
   Graines d'entraînement : 1, 2, 3.

## 6. Hypothèses de la phase 2

- **H2.1 (ingénierie)** : `JAVA-LAMA` résout au moins autant d'instances de HIST-180 qu'avant la phase 1 (79). Mesure d'ingénierie uniquement.
- **H2.2 (apport appris, même moteur)** : sur NEW-180, `JAVA-WL` résout au moins autant d'instances que `JAVA-LAMA` sur chacune des 3 graines,
  et la médiane, sur les instances résolues par les deux, du rapport des expansions WL/LAMA est < 0,8 dans au moins 3 domaines.
  Réfutée si l'une des deux conditions échoue sur une majorité de graines.
- **H2.3 (écart à l'état de l'art)** : aucune hypothèse de supériorité sur `FD-LAMA` ; l'écart est rapporté par domaine et par niveau.

Analyse : résultats appariés par instance ; test du signe sur les instances où une seule méthode résout ; IC bootstrap à 95 % des rapports d'expansions.

## 7. Phase 3 — architecture neuro-inspirée (hypothèses à tester, aucun entraînement avant validation de ce plan)

Mécanismes, décrits fonctionnellement, sans prétention d'équivalence biologique :

- **S — saillance dirigée par le but** : poids appris sur objets, relations et actions, conditionnés par le but, utilisés pour restreindre ou ordonner les entrées du modèle.
- **P — simulation prospective** (inspiration fonctionnelle hippocampique) : déroulés courts de l'état futur avec le **moteur de transition exact**, guidés par le modèle ; aucune prédiction apprise des transitions présentée comme une simulation exacte.
- **G — sélection et inhibition d'actions** (inspiration cortico-striatale) : classement appris des actions candidates avec inhibition des actions annulant un progrès récent ou ramenant à un état visité.
- **M — contrôleur métacognitif** : arbitre entre intuition (suivi glouton de G) et délibération (recherche guidée), à partir d'un signal de conflit/incertitude (marge entre les deux meilleures actions, désaccord avec l'heuristique calculée).

Hypothèses et seuils (évalués sur NEW-900, 3 graines) :

- **H3.1** : l'architecture complète résout au moins 5 % d'instances de plus que la meilleure configuration fixe {intuition seule, délibération seule} à budget égal, sans perte dans plus de 2 domaines.
- **H3.2** : le contrôleur M réduit le temps total d'au moins 20 % par rapport à la délibération seule, à nombre d'instances résolues égal (±2 %).
- **H3.3** : la saillance S ne dégrade pas la couverture (≤ 1 % de perte) tout en réduisant la taille des entrées d'au moins 30 %.

Ablations obligatoires : −S, −P, −G (sans inhibition), −M (arbitrage fixe), saillance aléatoire (contrôle), heuristique calculée seule.
Une hypothèse non atteinte est rapportée comme réfutée ; aucun seuil ne sera ajusté après observation.
