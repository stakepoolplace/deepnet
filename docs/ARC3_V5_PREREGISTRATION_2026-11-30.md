# Préenregistrement — ARC-AGI-3 v5 : mécanismes génériques à plusieurs niveaux d'abstraction, générateur de jeux (30 novembre 2026)

Rédigé **avant** l'écriture du code v5, avant toute partie v5 et avant toute partie sur les jeux du générateur.
Les résultats seront publiés même si les hypothèses sont réfutées.
Références :
- v3 (`rcrn`, `experiments/benchmarks/arc3-rcrn-20261129`) ;
- v4 (`v4`, `experiments/benchmarks/arc3-v4-20261129`, hypothèses V1–V4 réfutées).

Répertoire d'expérience : `experiments/benchmarks/arc3-v5-20261130/`.

## Pourquoi un générateur

- Aucun jeu ARC-AGI-3 neuf n'est disponible localement, et il n'y a pas de clé API.
- Les 25 jeux locaux sont contaminés :
  - 12 ont servi au développement de v4 ;
  - parmi les 13 autres, tn36, cn04, lf52, su15 et cd82 ont été diagnostiqués après coup.
- Un générateur procédural fournit un nombre illimité de jeux de développement.
- Ses familles de jeux tenues à l'écart fournissent un test de généralisation compositionnelle.
- Les 25 jeux réels ne sont plus joués ni inspectés pendant le développement. Ils servent de **test externe**, avec contamination
  déclarée.

Limite déclarée : le même auteur écrit le générateur et l'agent. Un succès sur les jeux générés mesure donc la conformité à une
spécification générique, pas une généralisation garantie. Seul le test sur les jeux réels est externe.

## Le générateur (`scripts/arc3_gen.py`)

Il suit le même protocole de lignes que `scripts/arc3_bridge.py` (`R`, `A k`, `C x y`, `Q`) et produit le même JSON d'observation :
- trame 64×64 ;
- 16 couleurs ;
- état `NOT_FINISHED`, `GAME_OVER` ou `WIN` ;
- niveaux réussis et nombre de niveaux ;
- actions disponibles.

L'agent ne voit que les trames. Le solveur interne du générateur, qui garantit la solubilité, n'est jamais accessible à l'agent.

Un jeu est la composition aléatoire, déterminée par son identifiant, de quatre éléments.

**Une dynamique :**
- *avatar* : ACTION1–4 déplacent un avatar d'une case, et les murs bloquent ;
- *pousser* : l'avatar pousse les blocs si la case suivante est libre ;
- *sélection* : un clic sélectionne un objet, puis ACTION1–4 le déplacent ;
- *bascule* : un clic fait tourner la couleur d'une case dans un cycle de k couleurs ;
- *rotation* : un clic tourne de 90° le contenu d'une tuile ;
- *voisinage* : un clic inverse la couleur d'une case et de ses 4 voisines ;
- *inclinaison* : ACTION1–4 font glisser tous les blocs mobiles jusqu'à un obstacle.

**Un but :**
- *atteindre* une case marquée ;
- *collecter* tous les objets ;
- *cibles* : tous les blocs sur des cibles ;
- *copier* un motif de référence affiché ;
- *uniformiser* les couleurs ;
- *symétrie* gauche-droite ;
- *regrouper* chaque couleur en un seul objet connexe ;
- *séparer* : aucune paire de cases voisines de même couleur.

**Des modificateurs**, tirés avec les mêmes probabilités dans toutes les partitions :
- compteur d'actions par vie, avec `GAME_OVER` à épuisement ;
- cases mortelles (dynamiques à avatar) ;
- validation par ACTION5 : le but n'est vérifié qu'à l'appui ;
- ACTION7 = annulation ;
- objet décoratif animé.

**Un rendu :**
- couleurs des rôles tirées au hasard pour chaque jeu ;
- échelle et espacement des cases ;
- barre d'état (compteur) et indicateur de niveau sur les bords.

Chaque jeu a **5 niveaux** de difficulté croissante (taille, nombre d'objets, longueur de solution). Les mécaniques sont les
mêmes d'un niveau à l'autre ; la disposition est nouvelle à chaque niveau. La solubilité est garantie par construction :
- mélange inverse depuis un état but, pour les dynamiques réversibles ;
- recherche exhaustive, pour *pousser* et *inclinaison*.

Le générateur vérifie que l'état initial ne satisfait pas déjà le but.

### Partition (fixée ici, avant tout code)

| | Combinaisons dynamique + but |
|---|---|
| Développement (10) | avatar+atteindre, avatar+collecter, pousser+cibles, sélection+cibles, sélection+regrouper, sélection+symétrie, bascule+copier, bascule+uniformiser, rotation+copier, voisinage+uniformiser |
| Test A, combinaisons nouvelles (3) | bascule+symétrie, voisinage+copier, rotation+symétrie |
| Test B, dynamique jamais vue (2) | inclinaison+cibles, inclinaison+regrouper |
| Test C, but jamais vu (2) | sélection+séparer, bascule+séparer |

- 60 jeux de développement (`dev-000` à `dev-059`, 6 par combinaison) ;
- 56 jeux de test (`test-000` à `test-055`, 8 par combinaison).

La combinaison et les modificateurs de chaque jeu se déduisent de son identifiant.

### Calibrage et figement du générateur

- Le générateur n'est calibré qu'avec v3, sur les jeux de développement, graines 90–99.
- Seuls des paramètres globaux, appliqués à l'identique au test, peuvent être ajustés : longueurs de mélange, longueur de vie.
- Cible : v3 réussit le niveau 1 dans 40 à 80 % des jeux de développement, pour éviter les effets de plancher et de plafond.
- Le générateur est ensuite **figé**, et son empreinte sha256 est consignée dans `SPLIT.md`, avant la première partie v5.
- Aucun jeu de test n'est joué ni rendu avant l'évaluation finale.
- Un test unitaire vérifie, pour chaque niveau de chaque jeu, que la solution interne gagne bien par le protocole.

## Architecture v5 : trois principes, chacun appliqué à plusieurs niveaux d'abstraction

v5 conserve :
- la perception, la carte cognitive et les masques de v4 ;
- le réseau RCRN `ArcNet` (autodiff Java, appris en ligne) ;
- le modèle du monde absolu de v4 et l'imagination.

Chaque principe est implémenté **une fois**, de façon générique, et instancié à plusieurs niveaux :
1. effets des actions ;
2. objets et schémas ;
3. buts ;
4. stratégie (métacognition).

### P1 — Hypothèses en compétition, sélection bayésienne avec a priori d'Occam, révision par l'erreur de prédiction

Bases :
- cerveau bayésien et codage prédictif (Rao & Ballard, 1999 ; Friston, 2010) ;
- surveillance et création d'hypothèses par le cortex préfrontal (Collins & Koechlin, 2012 ; Donoso, Collins & Koechlin, 2014) ;
- longueur de description minimale (Rissanen, 1978).

Chaque hypothèse a un log-postérieur égal à la log-vraisemblance des observations moins λ × sa complexité.

- **Niveau effets** : pour chaque action, plusieurs familles de règles sont en compétition :
  - la table locale absolue de v4 ;
  - des règles **relatives aux objets** : déplacement d'une classe d'objets avec blocage appris (pas unique ou glissement
    jusqu'à l'obstacle), recoloration de l'objet cliqué, transport relatif dans la boîte de l'objet cliqué (rotation),
    effets sur les cases voisines exprimés en unités d'objet.

  Chaque prédiction est confrontée à l'observation suivante. La famille la mieux prédictive est utilisée pour l'imagination.
- **Niveau buts** : des **prédicats générés par une grammaire générique**, et non plus 7 buts écrits à la main.
  - Mesures de violation V(s) ≥ 0, où le but est V = 0 :
    - effectifs par couleur (effacer une couleur, n'en garder qu'un objet connexe) ;
    - relations entre couleurs (contact, recouvrement, alignement), avec les quantificateurs « chaque objet de A a un partenaire B »
      et « aucune paire A–B » ;
    - symétries gauche-droite et haut-bas ;
    - uniformité ;
    - égalité de deux panneaux congruents.
  - Chaque relation existe **dans les deux sens**.
  - La vraisemblance vient du rejeu inverse (exactitude du classement des états par distance observée à la victoire, tempérée).
  - Une **réfutation** a lieu quand un état satisfait le prédicat (V = 0) sans victoire après l'essai des actions disponibles.

  La grammaire est fixée par ce document et n'est pas étendue pendant le développement.

### P2 — Schémas : séparer la structure du contenu, et transférer le crédit d'un niveau au suivant

Bases :
- schémas et consolidation rapide (Tse et al., 2007) ;
- carte cognitive et factorisation structure/contenu de l'hippocampe et du cortex entorhinal (Behrens et al., 2018 ;
  Whittington et al., 2020) ;
- traces d'éligibilité et règles à trois facteurs (Gerstner et al., 2018 ; Schultz, Dayan & Montague, 1997) ;
- découpage en séquences par les ganglions de la base (Graybiel, 1998).

- **Niveau effets** : les règles relatives aux objets **persistent d'un niveau à l'autre** et servent d'a priori au niveau
  suivant. En v4, tout repartait de zéro.
- **Niveau objets et actions** : à chaque victoire, une trace d'éligibilité donne du crédit aux (type d'action, classe d'objet)
  du chemin observé vers la victoire.
  - Ce crédit est une entrée du réseau RCRN ; il en apprend l'utilité.
  - Il élève la priorité de ces actions aux niveaux suivants.
- **Niveau buts** : le postérieur sur les prédicats est transmis d'un niveau à l'autre.
- **Niveau stratégie** : les poids du métacontrôleur sont transmis.

### P3 — Exploration et exploitation comme un jeu répété contre la nature

Bases :
- algorithme *Hedge*, poids multiplicatifs et bandit adversarial EXP3 (Freund & Schapire, 1999 ; Auer et al., 2002) ;
- échantillonnage de Thompson (Thompson, 1933) ;
- valeur de l'information (Howard, 1966) et valeur épistémique (Friston et al., 2015) ;
- exploration dirigée et aléatoire chez l'humain (Wilson et al., 2014) ;
- curiosité comme recherche d'information (Gottlieb et al., 2013) ;
- gain adaptatif locus cœruleus–noradrénaline (Aston-Jones & Cohen, 2005).

- **Niveau effets** : parmi les actions non testées, la priorité tient compte de la **surprise attendue** : une action dont le
  modèle du monde ne sait pas prédire l'effet a une valeur d'information.
- **Persévération conditionnée** : une action n'est répétée que tant que son effet reste **surprenant**. Un effet devenu
  prévisible arrête la course, ce qui corrige le piège de tn36. En v4, il suffisait que l'état soit nouveau.
- **Niveau buts** : à chaque vie, à partir du niveau 2, l'hypothèse poursuivie est tirée selon le postérieur (Thompson).
- **Niveau stratégie** : un métacontrôleur EXP3 choisit, par fenêtres d'actions, entre les stratégies d'exploration :
  - point de clic aléatoire sans persévération, comme v3 ;
  - clic central avec persévération, comme v4.

  Sa récompense est le **taux de surprise** (part des actions dont l'effet n'était pas prédit). Ce n'est pas le taux d'états
  nouveaux, qui récompensait les pièges.

Contraintes maintenues :
- le moteur n'est jamais cloné ni interrogé ;
- les clics utilisent des coordonnées entières ;
- ACTION7 n'est utilisée qu'après vérification qu'elle se comporte comme une annulation ;
- aucune règle propre à un jeu ou à une famille du générateur n'est introduite dans les mécanismes neuronaux ou symboliques.

## Conditions (modes de `ArcAgent`)

| Mode | Description |
|---|---|
| `rcrn` | v3, référence |
| `v4` | v4, référence |
| `v5` | architecture complète |
| `v5-notransfer` | règles relatives, crédit d'éligibilité et poids du métacontrôleur remis à zéro à chaque niveau |
| `v5-fixedgoal` | les 7 hypothèses de but de v4 (un seul sens) à la place de la grammaire |
| `v5-nometa` | stratégie fixe de v4 (clic central, persévération sur la nouveauté), sans EXP3 ni surprise |
| `v5-nonet` | sans réseau RCRN : groupes de priorité a priori, choix uniforme parmi les actions ouvertes |

Le mode `v5-nonet` isole la contribution neuronale.

## Évaluation (figée)

- **Jeux générés de test** (56 jeux, graines 1–3, 2 000 actions) : les 7 modes, soit 1 176 parties.
- **Jeux ARC-AGI-3 réels** (25 jeux, graines 4–13, 2 000 actions) : `rcrn` et `v5`, soit 500 parties.
- Délai maximal de 1 800 s par partie. Aucune variable de diagnostic `ARC_*` n'est définie.
- Une partie en erreur ou hors délai compte pour 0 niveau.

**Mesures :**
- niveaux réussis (somme sur les jeux, moyenne sur les graines) ;
- « niveaux ≥ 2 » : somme de max(0, niveaux − 1), qui mesure le transfert ;
- couples (jeu, graine) avec au moins un niveau ;
- intervalle de confiance bootstrap à 95 % apparié sur les jeux (10 000 tirages, graines moyennées par jeu).

## Hypothèses (seuils non modifiables)

- **H1 (principale, jeux générés de test)** : `v5` réussit au moins 1,25 fois les niveaux de `rcrn` **et** au moins 1,25 fois ceux
  de `v4`. La borne basse de l'IC 95 % de `v5` − `rcrn` doit être > 0.
- **H2 (transfert)** : niveaux ≥ 2 de `v5-notransfer` ≤ 0,8 × niveaux ≥ 2 de `v5` (jeux générés de test).
- **H3 (grammaire de buts)** : niveaux ≥ 2 de `v5-fixedgoal` ≤ 0,8 × niveaux ≥ 2 de `v5` (jeux générés de test).
- **H4 (métacontrôle)** :
  - (a) non-régression : `v5` a au moins autant de couples (jeu, graine) avec au moins un niveau que `rcrn`, sur les jeux
    générés de test **et** sur les jeux réels ;
  - (b) niveaux de `v5-nometa` ≤ 0,9 × niveaux de `v5` (jeux générés de test).
- **H5 (contribution neuronale)** : niveaux de `v5-nonet` ≤ 0,9 × niveaux de `v5` (jeux générés de test). Si H5 est réfutée,
  un succès de H1–H4 est attribué aux mécanismes symboliques (modèle du monde, grammaire, sélection), et non au réseau RCRN.
- **H6 (externe, jeux réels)** : `v5` réussit au moins 1,15 fois les niveaux de `rcrn` sur les 25 jeux ARC-AGI-3 (graines 4–13).
  La borne basse de l'IC 95 % doit être > 0.

Résultats décrits à part, sans hypothèse :
- jeux générés par sous-partition (A, B, C) ;
- actions par niveau ;
- taux de surprise ;
- hypothèses de but retenues et réfutées ;
- plans démentis ;
- choix du métacontrôleur.

## Déroulement

1. Implémenter le générateur et ses tests, calibrer avec v3 sur le développement, figer le générateur (empreinte dans
   `SPLIT.md`).
2. Développer v5 uniquement sur les jeux générés de développement, graines 90–99.
3. Figer v5 : un addendum daté décrit les constantes réglées et les résultats de développement, sans changer ce document.
4. Évaluer selon les conditions ci-dessus, puis analyser avec `analyze.py`, écrit avant les parties de test.

Toute déviation sera déclarée dans le rapport.
