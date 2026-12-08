# Préenregistrement — ARC-AGI-3 v7, phase A : diagnostic du verrou par oracles (1er décembre 2026)

Rédigé **avant** toute mesure de la phase A. Les résultats seront publiés même s'ils réfutent l'hypothèse.
Répertoire : `experiments/benchmarks/arc3-v7-20261201/`. Référence : v6 figé (`ARC3_V6_ADDENDUM_FREEZE_2026-11-30.md`).

## Hypothèse à vérifier (non présumée vraie)

H-A : l'échec de v6 sur les jeux réels tient à l'incapacité de construire des buts et des sous-buts à partir de la sémantique
fonctionnelle découverte, plutôt qu'à la perception, à la prédiction des transitions ou à la puissance de recherche.

## Périmètre

- **Seuls les 12 jeux réels de développement** (ar25 bp35 dc22 ft09 g50t ka59 lp85 ls20 r11l sc25 sp80 vc33) et les jeux générés
  de développement (`dev-000`…`dev-059`) sont utilisés. Les 13 jeux tenus à l'écart ne sont ni joués, ni lus, ni copiés.
- Les oracles vivent dans `experiments/benchmarks/arc3-v7-20261201/oracle/`, hors de `src/main/java`. L'agent autonome ne les importe pas.
- Les résultats d'oracle ne sont jamais présentés comme ceux de l'architecture.

## Oracle de recherche exacte (O-E) sur les jeux réels de développement

L'engin local est copié (`copy.deepcopy`) pour simuler des transitions exactes. C'est interdit à l'agent, permis à l'oracle de diagnostic.
Il fournit : un modèle parfait des transitions (oracle C), et la détection exacte de la victoire d'un niveau (partie de l'oracle B).
Il ne fournit **pas** de distance au but : la recherche est aveugle (largeur d'abord), donc il ne mesure pas l'oracle B complet.

- Actions candidates : actions simples disponibles, plus les clics sur un point par segment de couleur uniforme de la trame
  (au plus 40 points, déterministes). Approximation déclarée : l'espace de clic exact (4 096 cases) est réduit.
- État : empreinte de la trame (peut fusionner des états cachés distincts ; approximation déclarée).
- Budget : 20 000 expansions et 900 s par niveau ; les niveaux sont enchaînés depuis la solution trouvée.
- Mesures par jeu et par niveau : profondeur de la solution trouvée (ou échec), expansions, rapport à la référence humaine.

### Lecture préenregistrée

Pour un niveau 1 où v6 échoue à toutes les graines (six jeux à exactement 1 niveau, ka59 à 0) :
- si O-E le résout avec une profondeur ≤ 5 × la référence humaine : le verrou n'est ni la perception ni le modèle de transitions ;
  il tient au guidage (buts, sous-buts, exploration) → **H-A soutenue pour ce jeu** ;
- si O-E épuise son budget sans solution : la recherche aveugle est insuffisante, la question de l'oracle B reste ouverte
  (sous-buts instrumentaux nécessaires, ou espace trop vaste) → **H-A non tranchée** ;
- aucune conclusion sur un jeu où les deux résultats s'appliquent n'est tirée de l'absence de solution.

Seuil de décision global : H-A est soutenue si O-E résout le niveau 1 dans au moins la moitié des jeux où v6 plafonne à 1 niveau
(seuil fixé avant mesure ; 12 jeux seulement, donc aucune statistique inférentielle n'est revendiquée).

## Oracles sur les jeux générés de développement (B, C, D, E, F)

À préenregistrer dans un addendum avant exécution, une fois O-E mesuré, car leur utilité dépend de son résultat.

## Addendum du 1er décembre 2026 (avant exécution) — oracle B sur les jeux générés de développement

Ordre : O-E mesuré (voir `ARC3_V7_PHASE_A_RESULTS_2026-12-01.md`), puis cet addendum, puis l'exécution.

- **Oracle B** : v6 reçoit la vraie condition de victoire du jeu, injectée comme prédicat de la grammaire (log-facteur de Bayes
  +20 avant la première partie). Aucune autre modification : v6 doit encore trouver comment la satisfaire.
- **Jeux** : seulement les 6 combinaisons dont le but s'exprime sans couleur de rôle (36 jeux) : sélection+regrouper
  (`single(every)`), sélection+symétrie (`sym_lr`), bascule+uniformiser et voisinage+uniformiser (`uniform`), bascule+copier et
  rotation+copier (les deux panneaux `panels_lr` et `panels_ud` reçoivent l'injection ; l'oracle est donc plus faible pour ces deux).
  Les 4 autres combinaisons (atteindre, collecter, cibles) exigent des couleurs de rôle : non faites.
- **Graines** 96–98, mode `v6`. Référence : les parties v6 de développement existantes (`arc3-v6-20261130/dev/v6-b-gen.jsonl`).
- **Isolation** : l'oracle est une classe de l'arbre de test (`src/test/java/fr/rcrn/arc/OracleB.java`) ; le code principal ne reçoit qu'un
  crochet statique nul par défaut. Les classes sont compilées hors de `target/classes`.
- **Lecture préenregistrée** : si v6+B dépasse v6 d'au moins 10 % des niveaux (IC 95 % bootstrap sur les jeux > 0), l'inférence du but
  limite v6 sur ces jeux. Sinon, ce n'est pas le verrou sur les jeux générés, et cela ne dit rien des jeux réels.
- Les oracles C, D, E, F ne sont pas implémentés : ils exigent un accès au modèle de transitions et aux rôles des objets de
  l'agent, et ne sont pas justifiés avant d'avoir lu le résultat de B.
