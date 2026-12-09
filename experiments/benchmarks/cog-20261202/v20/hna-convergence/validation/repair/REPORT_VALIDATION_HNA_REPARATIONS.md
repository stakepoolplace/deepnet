# Vérification indépendante des correctifs HNA

Vérification en lecture seule du dépôt actif et de la livraison `/home/eric/hna-repair-20261209`. Le code de test, la reconstruction des classes, les réévaluations et le rejeu sont dans cette copie temporaire. OpenJDK Temurin 21.0.13+9, un processeur JVM, 512 Mio de tas. Aucun artefact du dépôt actif, checkpoint d'origine ou manifeste gelé n'a été édité par la validation.

## Identité de l'intégration

Les empreintes des **714 sources historiques** du manifeste antérieur aux ajouts correspondent à la livraison et au dépôt actif. Le patch annonce seulement six ajouts Java. Application réussie dans un répertoire vide et comparaison exacte des six fichiers à leurs équivalents actifs. Cinq sources sont les fichiers de la livraison principale. `HnaLearnedRoutes` correspond à la variante `routes-prior/source/fr/rcrn/icl/HnaLearnedRoutes.java`. L'autre version est volontairement conservée dans `src/main/java` pour reconstruire le premier pilote. Les historiques existants restent extérieurs au patch. Cette comparaison porte sur les sources recensées et les classpaths gelés, sans attester l'identité de sorties historiques absentes du dossier.

Les SHA-256 du patch, du document d'intégration, des protocoles et des classes des six phases, des fixtures ROUTES, des entrées d'ACTION-CHECK et des 22 groupes de résultats ont été vérifiés. Les signatures des checkpoints intègrent le manifeste gelé et ont été contrôlées par les procédures Java de restauration. [Patch](/home/eric/hna-repair-20261209/patch/INTEGRATION.md)

## Contrôles et reproduction

| Contrôle indépendant | Résultat |
|---|---|
| Reconstruction autonome des classpaths OPERATOR, ROUTES, ACTION, ACTION_NOOP, BILINEAR et de la surcouche ROUTES-PRIOR | 626 fichiers class avec SHA-256 identiques et sans classes supplémentaires |
| Tests historiques HNA et contrôles numériques des nouveaux lanceurs | T0 28/28, tests OPERATOR, BILINEAR, ROUTES, ROUTES-PRIOR, ACTION FRAME et NOOP réussis |
| Chargement des 22 cellules et nouvelle évaluation de leurs panneaux | 22 CSV identiques octet pour octet |
| Réévaluation ACTION-CHECK aux checkpoints DIRECT/DELTA | `fresh.csv` et `pairs.csv` identiques octet pour octet |
| Relance des 400 mises à jour NOOP_MIX depuis DELTA 1200 avec ses moments et son compteur Adam | `state-1600.bin` complet et `action.csv` identiques octet pour octet |
| Test indépendant du prior hors du test LITERALS livré | Biais initial log(5), pénalité 0,02 et différence finie justes sur 142 candidats dont huit littéraux |

Les échantillons des évaluations sont les panneaux d'origine. Ces reproductions permettent de contrôler la chaîne sources → classe → poids → score et la reprise numérique. Elles apportent une vérification d'implémentation, avec le même protocole et les mêmes données. [Reproduction](independent-reproduction.log) · [Test ciblé](targeted-checks.log)

## Portée des réparations

- **OPERATOR et BILINEAR.** La lecture à neuf coefficients, l'ordre matriciel et le calcul sur un nouvel argument correspondent au contrat. Pour les deux mondes BILINEAR, le flux d'entraînement contient les 36 paires d'actions ordonnées et produit 12 signatures distinctes. Les trois signatures de triplets retenues sont disjointes de ces signatures. Chaque panneau gauche, droit ou rayon inédit de 64 tirages comporte 37 suites lexicales distinctes et trois signatures fonctionnelles. Les **64/64** désignent les tirages réussis, avec quatre arguments par tirage. Le panneau équilibré à quatre feuilles comporte 64 suites distinctes mais ses 12 signatures figurent toutes déjà parmi les paires d'entraînement. Il vérifie la réutilisation et le parenthésage à quatre feuilles, avec un opérateur global déjà observable sous une autre décomposition. Les comptes d'appels distinguent produits matrice–matrice à la construction et matrice–vecteur à l'application. Ils ne mesurent pas une accélération du moteur. [Couverture](panel-coverage.log) · [Boucle d'ajustement et panneaux](/home/eric/hna-repair-20261209/src/main/java/fr/rcrn/icl/HnaBilinearComposition.java:35)
- **ROUTES-PRIOR.** Les poids appris règlent le mélange des candidats par action et sortie. L'initialisation et la pénalité constituent un choix conjoint qui privilégie huit littéraux parmi 142 candidats. Le dictionnaire et les observations à quatre facteurs sont fournis, et les vérités d'évaluation servent uniquement au score. Les jeux de données et les panneaux sont ceux du diagnostic rejoué. Les quatre cellules restaurées rendent leurs résultats exacts sur ce contraste. E2-B doit être interprété séparément de ce résultat. [Code du prior](/home/eric/hna-repair-20261209/routes-prior/source/fr/rcrn/icl/HnaLearnedRoutes.java:18)
- **ACTION FRAME et NOOP.** Le test d'objets permutés passe. L'inférence encode la scène, l'état courant et les deux rôles publics. Le verrou de conservation dépend de la faisabilité prédite. DELTA ajoute une classe de copie dans la distribution de sortie, tandis que DIRECT lit moins de classes dans les mêmes têtes. Les budgets et la quantité nominale de poids sont appariés. Dans VALID_NOOP, 128 tirages couvrent 127 observations distinctes de 97 scènes retenues. Les actions y sont exclusivement PROG0 (117) et PROG2 (11). Une réponse constante « légal + copie » résout ce panneau conditionnel. La réussite est à lire avec la conservation des résultats sur le panneau MIXED et le contrôle de continuation EXTRA. Les tests à un seul changement éclairent la dépendance au contexte des checkpoints FRAME, avant l'augmentation NOOP_MIX. [Générateur et score](/home/eric/hna-repair-20261209/src/main/java/fr/rcrn/icl/HnaActionNoopPilot.java:11) · [Distribution](targeted-checks.log)

## Rejouer

Copier la livraison dans un répertoire neuf et y copier `reproduce-independent.sh`. Le script crée `engine` et `evaluation` et exige leur absence. Lancer `./reproduce-independent.sh`. Il compile depuis les sources en Java autonome, vérifie les empreintes des classes et sépare les fichiers recalculés des checkpoints d'origine. `PanelCoverage.java` et `RepairTargetedChecks.java` documentent les contrôles de portée et du prior.

Aucune divergence numérique ni divergence de patch constatée dans ce périmètre. Les signatures des quatre feuilles et la concentration du panneau d'effets nuls limitent l'interprétation, sans invalider les résultats empiriques reproduits.
