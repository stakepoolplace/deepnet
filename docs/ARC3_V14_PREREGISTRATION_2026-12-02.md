# Préenregistrement — v14 : oracle conceptuel exact au niveau des objets, sur cogd-* (2 décembre 2026)

Rédigé **avant** toute implémentation de l'oracle v14, toute validation d'instrument et toute partie. Fait suite à v13 (`docs/ARC3_V13_PREREGISTRATION_2026-12-02.md`, résultats
inchangés, **invalide** pour l'identification du goulot parce que H-d est réfutée : précision de l'oracle 0,72). Aucun seuil de v12/v13 n'est modifié ; les écarts sont listés en §6 et motivés.
Répertoire : `experiments/benchmarks/cog-20261202/v14/`. Pas de phase 5, pas d'ARC-AGI-3, rien n'est poussé.

## 1. Diagnostic de l'oracle v13 (mesuré avant ce préenregistrement ; `v14/diag/analyze_oracle.py`, 26 rejeux X-oracle à comportement identique, 1334 prédictions)
Précision par origine du schéma utilisé : schémas de l'oracle 928/1289 = 0,72 ; schémas appris/fusionnés 21/45. Sur les 385 erreurs (affectations exclusives) :
- **68,3 % (263)** : prédictions sur l'objet **but** (CGoalClick). Le générateur exige que **toutes** les portes soient ouvertes (conjonction) ; l'oracle v13 encodait des paires « porte → but » prises une à une (disjonction). Décalage de sémantique générateur / langage de schémas, pas une erreur d'apprentissage.
- **24,9 % (96)** : schéma de l'oracle issu d'un autre niveau (couleurs/formes redistribuées par niveau) : conditions contextuelles (portée = niveau) perdues.
- **6,2 % (24)** : schéma appris ou fusionné (pas dans le fichier).
- 0,5 % (2) : autre.
Collisions de hash : 156/1334 prédictions portent sur un cible dont les attributs sont partagés par ≥ 2 objets du niveau (36 entre modules différents), mais seules 2 sont fausses : **hypothèse « collisions de hash » non soutenue comme cause d'erreur** en v13 (elle reste un risque d'ancrage pour v14, mesuré en §4).
Non testable sur cogc : états transitoires (la main de cogd), car cogc n'a pas de main.

## 2. Oracle v14 (diagnostic uniquement, jamais fourni à A, D, X)
`GroundOracle` (Java, nouveau, indépendant de `ConceptMemory` : aucun schéma, aucune fusion, aucun comptage appris). Informations **privilégiées** reçues, documentées :
(i) la géométrie de la grille du générateur (origine, taille de cellule) pour ancrer un segment perçu à une cellule ; (ii) pour chaque niveau : rôle de chaque cellule (acteur / porte, module) et paires acteur→porte vraies (identité individuelle, pas de hash d'apparence) ;
(iii) la règle de contexte du mécanisme : la main contient le dernier acteur cliqué du module tant qu'aucune porte n'a été cliquée ; une porte s'ouvre ssi la main contient son acteur ; une porte cliquée avec un autre acteur ou à vide vide la main ; un acteur utilisé disparaît. L'état de la main est reconstruit par l'oracle à partir des **clics observés** de l'agent, jamais lu dans le générateur.
Il **ne fournit pas** : la solution du niveau, une trajectoire, l'identité ni l'état de l'objet but, ni la conjonction « toutes les portes ouvertes » : sur le but, l'oracle **s'abstient** (la couverture est rapportée avec et sans but). Les objets hors modules Key (leurres, testeur, autres modules) : abstention, comptée.
Prédiction : pour un clic sur une porte non ouverte : « s'ouvre » ssi la main contient un acteur apparié ; pour un clic sur un acteur disponible : « pris » ; observable de vérité = changement de pixels dans la cellule cliquée (hors compteur, main et jauge) ; les erreurs d'**ancrage** (segment non rattaché à la bonne cellule/rôle) sont comptées à part des erreurs de **contenu** (rôle/paire/état prédit faux).
Les connaissances appris (ConceptMemory) tournent comme avant mais ne sont **pas utilisées** quand l'oracle est actif (isolement).
Exploitation, mêmes crochets qu'en v13 : D-oracle = `epistemicValue` (valeur 0 pour une porte prédite inerte maintenant ; 1,0 pour un acteur dont une porte appariée est fermée) ; X-oracle = plan de deux clics acteur puis porte via la file de plan (une paire par vie), identique à M13-X.

## 3. Validation de l'instrument (avant toute évaluation ; si un critère échoue, **l'expérience principale n'est pas lancée**)
Jeu **indépendant** de situations : séquences de clics sur le générateur cogd réel, graines distinctes de celles de l'expérience, 60 environnements des 192 (tous les niveaux), mélangeant : clics aléatoires sur objets, paires vraies, paires fausses, clic à vide, clic d'un second acteur (remplacement de la main), porte déjà ouverte, restart `R`, changements de niveau, environnements à plusieurs modules, objets visuellement identiques (leurres Q, hybrides de la tâche 15), tâche 15 (`any`) et testeur (abstention). L'observable est lu sur les images (pas sur l'état interne), le test Java rejoue la segmentation de l'agent.
Critères (minimum du préenregistrement ; viser 100 %) : exactitude globale ≥ 0,95 **et** ≥ 0,95 séparément sur prédictions positives et négatives ; couverture ≥ 0,95 des clics sur objets de module Key (hors but), et couverture sur les clics hors Key rapportée sans seuil ; erreurs d'ancrage ≤ 1 % ; au moins 200 prédictions positives et 200 négatives ; plans injectés bien reçus (test de plomberie : en environnement de test à main exacte, un plan oracle ouvre la porte visée dans ≥ 95 % des cas).
En cogd la validation ne peut pas être contournée par l'abstention : le seuil de couverture s'applique avant l'exactitude.

## 4. Expérience principale (seulement si §3 satisfait)
Environnements : cogd-* dont **tous les niveaux sont Key seul** (module Key + objet but), sans testeur, leurre ni variante `any` (règle fixée par script `truth_d.py`, avant mesure) : 16 environnements (01-0,01-3,02-0,02-3,04-0,04-3,06-0,06-3,08-0,08-3,12-0,12-3,14-0,14-2,14-3,14-5), tous de l'indice de développement du générateur (`ConceptMemory`, `ObjectModel` n'ont jamais été réglés sur cogd) ; 5 graines (1–5), budget 2 000 actions. 5 conditions comme en v13 : A = `v9`, D = `v12-d`, D-oracle = `v12-d` + oracle, X = `v13-x`, X-oracle = `v13-x` + oracle. 400 parties.
Mesures par partie (en plus de v13) : concepts activés (clics sur objets rôle acteur/porte prédits), correctement ancrés ; prédictions oracle justes/fausses (positives/négatives) ; plans déclenchés / exécutés (les deux clics émis consécutivement) / ayant ouvert la porte visée / dans un niveau finalement résolu ; actions induites inutiles (clics de plan sans ouverture, plans sur porte déjà ouverte) ; temps de calcul ; actions par niveau ; niveaux résolus.

## 5. Hypothèses et seuils (inchangés par rapport à v13 ; moyennes par environnement, IC95 % bootstrap apparié sur environnement × graine)
- **H-a** : D-oracle ≤ 0,85 × A. **H-b** : X-oracle ≤ 0,75 × A, IC(X-oracle − A) < 0. **H-c** : X ≤ 0,90 × A, IC < 0. **H-e** : X ≥ 0,95 × A en niveaux gagnés.
- **H-d** (validité, mesure de contrôle) : en parties oracle, précision des prédictions de l'oracle ≥ 0,95 ET couverture ≥ 0,95 et plans > 0 ; sinon l'expérience est invalide, quel que soit le résultat des autres.
Lecture prévue (§9 de la commande) : oracle exact qui améliore significativement → priorité à la qualité d'acquisition ; qui n'améliore pas → exploitation, pertinence, décision ; les deux déficients → expérience factorielle.
Aucune conclusion plus forte que les données ; v14 ne tranche que ce qu'un oracle exact et une exploitation par plan permettent de tester.

## 6. Écarts par rapport à v13 (motivés, fixés avant mesure)
1. Générateur `cogd-*` au lieu de `cogc-*` (validité du benchmark ; audit `AUDIT_BENCHMARK_VALIDITY.md`) ; environnements Key seul (déjà le choix v13).
2. Métrique principale = **coût par niveau censuré** = actions consommées ÷ niveaux de l'environnement (un niveau non résolu coûte tout le budget restant) : v13 ne comptait que les niveaux résolus et pouvait masquer des échecs. La métrique v13 (actions par niveau résolu) et le taux de résolution (niveaux résolus ÷ niveaux) sont rapportés à côté, avec le nombre de parties non terminées. Les seuils 0,85 / 0,75 / 0,90 s'appliquent à la métrique censurée.
3. Oracle au niveau de l'objet avec abstention sur le but (au lieu de schémas par attributs).
4. 16 environnements × 5 graines × 5 conditions (v13 : 13 × 5 × 5).
Plan d'analyse écrit avant les parties : `v14/analyze.py`. Analyse de la chaîne concept → décision (§6 de la commande) : compteurs de chaque maillon, comparés entre D-oracle et X-oracle ; l'explication de « plus de plans sans amélioration » en v13 est une **hypothèse** (plans sur une porte sans acteur disponible, ou plans après que les portes sont déjà tentées) vérifiée sur les compteurs, pas présupposée.
