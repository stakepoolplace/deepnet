# Phase A (v7), oracle de recherche exacte O-E — résultats (1er décembre 2026)

Données : `experiments/benchmarks/arc3-v7-20261201/oracle/results-oe.jsonl` (12 jeux de développement, 0 action en erreur).
Les premiers résultats (`results-oe-INVALID-actions-bug.jsonl`) sont invalides : l'oracle appelait `GameAction(k)` au lieu de
`GameAction.from_id(k)`, et toutes les actions simples échouaient en silence. Défaut détecté (1 expansion seulement), corrigé, rejoué.

## Erreur de rédaction du préenregistrement, déclarée
Le texte visait « un niveau 1 où v6 échoue » et citait « six jeux à exactement 1 niveau ». Or un jeu à exactement 1 niveau est un
jeu où v6 **gagne** le niveau 1 et échoue au niveau 2. Seul ka59 (0 niveau) échoue au niveau 1. Le seuil écrit (O-E résout le
niveau 1 dans la moitié des jeux plafonnés) est atteint à la lettre (5 sur 7) mais n'a aucune valeur de preuve. Il n'est pas retenu.
Le critère pertinent est le niveau suivant, sur lequel le préenregistrement ne s'est pas prononcé. Il est donc rapporté sans verdict.

## Résultats (profondeur trouvée / référence humaine ; budget : 600 s par niveau, la limite de temps a joué avant les 20 000 expansions)
| Jeu | v6 (niveaux) | O-E |
|---|---|---|
| ka59 | 0 | N1 : 11/28 (3 516 exp.), N2 non résolu (temps) |
| sp80 | 1 | N1 : 4/39, N2 : 7/58 (4 018 exp.), N3 non résolu |
| ls20, ft09, r11l | 1 | N1 résolu (13/22, 4/43, 3/22), N2 non résolu (temps) |
| ar25 | 1,5 | N1 : 15/32, N2 non résolu |
| lp85, vc33 | 3,4 ; 2,1 | N1 résolu ; vc33 N2 aussi ; suites non résolues |
| bp35, dc22 | 1 | N1 non résolu (temps) |
| g50t, sc25 | 0,4 ; 1,1 | **oracle non valide** : file épuisée après 1 854 et 1 expansions sans victoire (fusion d'états par empreinte de trame, états cachés ou irréversibles) |

## Ce qu'on peut dire
- Avec un modèle exact et la détection de victoire, une recherche aveugle résout le niveau 1 de ka59, que v6 n'a jamais passé, en
  11 actions (référence humaine 28). Le verrou de ka59 n'est donc ni la perception ni la taille de l'espace de recherche : c'est le
  modèle appris ou le guidage vers le but.
- Pour sp80, la même recherche passe le niveau 2 (profondeur 7) que v6 n'atteint pas.
- Aux niveaux suivants des autres jeux, la recherche aveugle épuise son temps. Cela n'établit rien : le budget était court
  (750 à 7 300 expansions). H-A n'est ni soutenue ni réfutée par O-E.
- O-E ne fournit pas de distance au but : il ne peut pas séparer « but inconnu » de « sous-buts nécessaires ».

## Oracle B (vraie condition de victoire), jeux générés de développement — résultats
Données : `experiments/benchmarks/arc3-v7-20261201/oracle-b/results.jsonl` (108 parties, 36 jeux, graines 96–98, 0 erreur interne).
Référence : parties v6 de développement existantes, mêmes jeux et graines.

- v6 + B : 134,7 niveaux ; v6 : 104,0 ; écart **+30,7** [+18,0 ; +45,3] (IC 95 % bootstrap sur les jeux), soit +29 %.
  Le seuil préenregistré (≥ +10 %, IC > 0) est atteint : **sur ces jeux, l'inférence du but limite v6.**
- Par combinaison (niveaux par jeu, v6 → B) : sélection+regrouper 3,33 → 4,28 ; sélection+symétrie 2,78 → 3,89 ; bascule+copier
  2,22 → 4,11 ; rotation+copier 2,11 → 3,00 ; voisinage+uniformiser 1,89 → 2,33 ; bascule+uniformiser 5,00 → 4,83 (plafond).
- Même avec le but, v6 reste loin de 5 niveaux (4 combinaisons sur 6 sous 4,3) : le but n'est pas le seul verrou.

Limites : ce but est exprimable par la grammaire par construction ; B ne dit rien des jeux réels. Pour copier, l'oracle injecte deux
prédicats (plus faible). Les 4 combinaisons avec couleurs de rôle ne sont pas testées. Oracles C, D, E, F non réalisés.

## Lecture d'ensemble de la phase A
| Constat | Preuve |
|---|---|
| Le but limite v6 quand il est exprimable | oracle B : +29 % (jeux générés) |
| ka59 : le but est exprimable (`inside_all(e,4)`), mais l'effet du clic (transfert du contrôle entre objets) n'est pas compris | chemin O-E de 11 actions avec 1 clic ; prédictions de clic 4/81 (absolu), 1/2 (objets) |
| sp80 niveau 2 : solution de 7 actions (4 déplacements, 1 clic, ACTION5) | O-E ; cause de l'échec de v6 non examinée |
| Les niveaux ≥ 2 des jeux réels ne sont pas atteints par recherche aveugle dans le budget | O-E, budget court |
H-A n'est donc pas réfutée mais pas démontrée pour les jeux réels : les deux seuls verrous identifiés sur des jeux réels sont la
compréhension de l'effet des clics (ka59) et une cause inconnue (sp80).
