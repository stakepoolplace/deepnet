# Audit de code, phase 0 : agent ARC-AGI-3 (v1 à v11) et construction de concepts abstraits

Périmètre lu intégralement : `src/main/java/fr/rcrn/arc/{ArcAgent,ObjectModel,GoalGrammar,CognitiveMap,WorldModel,ArcNet,LlmGoals,Hedge,Goal}.java`, `scripts/arc3_llm_goal.py`, `scripts/arc3_bridge2.py`. `GoalModel.java` : parcouru seulement (prédécesseur v4, non utilisé par le chemin v5+ avec `GoalGrammar`). `scripts/arc3_gen.py` : seul l'en-tête a été lu. C'est un générateur de jeux de développement/test, pas l'agent. Les chemins sont relatifs à `fr/rcrn/arc/` pour le Java. Aucune exécution, aucune modification.

## 1. Fonction par fonction

### 1.1 Perception / représentation d'objets
- **Où.** `CognitiveMap.segments` (`CognitiveMap.java:191`) : composantes 4-connexes de même couleur. `ObjectModel.Scene` (`ObjectModel.java:33-43`) : figure/fond, `objs`, `segOf`. Masque de barres d'état : `CognitiveMap.statusMask` (210-223). Les copies `GoalGrammar.base` (222) et `LlmGoals.objects` (19) reprennent la même convention. Le `Obj` avec hash de forme invariant par translation (`ArcAgent.java:31-46`) n'est utilisé que dans les modes hérités (`decide` hors v4, 568+).
- **Appris.** Rien. La perception est entièrement imposée.
- **Imposé.** 4-connexité et couleur pour définir l'objet. Sol = couleur couvrant au moins 15 % de l'image (`GROUND`, `ObjectModel.java:32`). Objet = segment de moins de 30 % de l'image (42). Fond = couleur majoritaire. `MAX_OBJ=24`. Barres d'état : `EDGE=3, RATIO=5, TWINS=3` (`CognitiveMap.java:186`). Priorité de clic : « saillant » = couleur 6 à 15 (232-235), biais sur les indices de couleur. Les couleurs sont des indices absolus 0..16.
- **Existant utile.** Les tailles sont déjà exprimées en unités propres à l'objet. `ObjectModel.kindKey` (325) et `sameKind` (289) donnent un « type » = (couleur, largeur, hauteur).
- **Manques.** Pas de forme dans la perception v5+ (`Seg` n'a pas de hash de forme). Pas de parties/tout, sauf `body` par destin commun (101-108). Pas de propriétés non chromatiques (symétrie, motif interne). Seul `pattern` (GoalGrammar 291-317) analyse l'intérieur d'un objet.

### 1.2 Permanence / identité
- **Où.** Il n'y a pas d'identité persistante en v5+. `ObjectModel.learnSimple` (219-227) apparie chaque objet touché à une copie déplacée dans `S2` (même couleur, même aire, même boîte, déplacement purement horizontal ou vertical, le plus petit). Le suivi glouton `ArcAgent.track` (50-57, couleur+forme puis couleur) est mort pour v4+ (`observe` retourne en 637). La mémoire de fond `ObjectModel.remember` / `memory` (110, 61) est une forme de permanence du fond : un pixel révélé reprend sa dernière couleur. Elle n'est active qu'avec `causal`, et par niveau (`ArcAgent.memory`, 337).
- **Appris.** Le déplacement et la couleur de remplissage laissée (`Move.vacated`).
- **Imposé.** L'appariement par égalité exacte de taille. Il échoue en cas de rotation, de recoloration ou de fusion, d'où `carried` (263), qui teste pixel par pixel.
- **Manques.** Pas de graphe d'identités dans le temps ni de notion de création/destruction. Les deux sont inférées seulement par différence d'image.

### 1.3 Représentation d'événement
- **Où.** Implicite. `ObjectModel.observe` (191-201) calcule `delta` (pixels changés hors autonomes) puis `disp` (objet → déplacement). `CognitiveMap.record` (81-90) stocke seulement (clé d'état, commande, clé d'état résultante, statut `CHANGED/NO_EFFECT/DEAD`).
- **Manques.** Il n'existe aucune structure « événement » (agent, patient, déplacement, causes, changements d'attributs). Les événements se perdent dans les compteurs agrégés. Les transitions brutes ne sont récupérables que par `gridOfKey` sur les nœuds de la carte (`ArcAgent.java:421`, déjà utilisé par `synthesizeDynamics`, 145-153).

### 1.4 Apprentissage de transitions
Quatre modèles concurrents.
1. **`ObjectModel`** (règles relatives aux objets, transférables). Translation `Move` stockée en unités de la taille propre de l'objet (rx, ry ; `ObjectModel.java:48, 241`), hypothèses pas/glissade concurrentes, solidité par couleur (`pass/block`, `pass2/block2` v6), poussée (`pushed`), entraînement (`attach`, `bond`), mouvement conditionnel par marqueur (`cond`, `marker` 90), recoloration au clic (`Click`, décalages en dixièmes de la taille cliquée, 180), sélection exclusive (`Sel`, v7), clic situé (`seenClicks`, v8), pixels autonomes (`learnAuto`, 203), danger (`dead2`, `deadTouch`). Chaque règle porte ses compteurs succès/échec : `reliable()` = au moins 2 succès et (ok+1)/(ok+fail+2) ≥ 0,75 (`RELIABLE`, `MIN_OK`, 28, 50).
2. **`WorldModel`** (`WorldModel.java:16-69`) : table absolue par niveau et par action (région réécrite dilatée au plus 2 fois, plus transport de cellules). Pas d'objets, pas de transfert.
3. **`ArcNet`** (`ArcNet.java:12-63`) : MLP 3×38→64→32→2 ou 3 sorties. Voir 1.11.
4. **Dynamique LLM** (v11 M11-D).

Arbitrage : `ArcAgent.pick` / `predictCombined` (356-361), précision bayésienne lissée par type d'action (v6).
- **Imposé.** Toute la famille de règles (déplacement, poussée, solidité, recoloration, sélection, autonomie) est écrite à la main. Ce qui est appris, ce sont les paramètres : vecteur, couleurs concernées, cartes de couleurs.
- **Existant utile.** Les règles sont déjà numériques, relatives et falsifiables (compteurs), avec des types d'unités de mesure.

### 1.5 Découverte de régularités
- **Où.** Les compteurs de `ObjectModel` (`attach`, `bond`, `cond`, `pass2`, `still`, `noEffect`), `learnSimple` / `recordCausal` (268-287). La condition d'un mouvement est « la couleur marqueur contenue ou touchante » (`markers`, 92) : une découverte de cause latente, parmi des couleurs seulement.
- **Imposé.** Les relations candidates sont les seules familles : contenu dans, touchant, même déplacement. Pas de recherche de régularités sur d'autres prédicats.
- **Manque central.** Aucune généralisation entre couleurs. La clé est `a*17+c` (`key`, 77) et `key3` (62) : une règle apprise pour la couleur 9 ne dit rien de la couleur 11.

### 1.6 Mémoire épisodique
- **Où.** `CognitiveMap.nodes` (34) : états masqués (image sous forme de chaîne, `key`, 229) et arêtes observées, **une carte par niveau** (`ArcAgent.maps`, 124). `history`, `deathTimes` (265), `failBefore/After` (144), `winGrids` (171), `seenClicks` (324), `credit` (338).
- **Usage.** Replay arrière (`distancesTo`, 49-55) pour la preuve de but. Navigation par BFS sur arêtes `CHANGED`. Dyna (`ArcAgent.search`, 435-436).
- **Manques.** Les cartes et `WorldModel` sont détruits au raffinement métacognitif (512) et ne sont pas réutilisés entre niveaux. Pas de mémoire d'exemples/contre-exemples associée à une règle (provenance).

### 1.7 Génération / falsification d'hypothèses
- **Hypothèses de but : `GoalGrammar`** (`GoalGrammar.java:23-193`).
  - Espace : `C=16, REL=6, UN=32, AGG=7, GL=5`, soit `P = 44 + 6·256 = 1580` (ligne 24). Puis v9 `NEST=16, NEST_ALL, PAT=16` donne `PX=1613` (26). Puis 8 emplacements `EXT` donnent `PE=1621` (28). Le « 1573 » de la mission ne correspond pas aux constantes : j'obtiens 1580 de base.
  - Familles (`FAMN`, 81) : clear, single, approach_all, contact_none, inside_all, inside_none, aligned_all, aligned_none, sym_lr, sym_ud, uniform, panels_lr, panels_ud, nest, pattern.
  - Chaque prédicat est une mesure de violation V ≥ 0, le but étant V = 0.
  - Valeurs numériques fixes : `LAMBDA=1, TAU=1, FALSIFY=3, KAPPA=0.02, EPS_WIN=0.05, NEFF=40, PAIRS=4000, TEST_COOLDOWN=60, PLAUSIBLE=5`. Seuils géométriques dans `touch/aligned/inside` (197-204) et `nest` (276-280) ; `pattern` est cousu pour des icônes 3×3 en réseau (291-317).
- **Score** (`score`, 74) = −λ·complexité + lbf − 3·fals + bonus de famille. `complexity` (73) ne compte que les arguments de couleur : c'est un MDL rudimentaire.
- **Preuves** : lbf d'ordre (`rankLbf`, 182) sur la distance inverse de replay ; lbf « V=0 sur l'image gagnante observée » (`onWin`, 163-165) ; `levelStart` (156) ; falsification `notGoal` (138-142) ; Thompson (`newAttempt`, 129).
- **Hypothèses de dynamique.** Elles sont au niveau des compteurs d'`ObjectModel` (pas contre glissade, condition de marqueur). Aucun mécanisme générique de génération d'hypothèses causales.
- **Imposé.** Tout le vocabulaire ci-dessus. `LIBRARY` (`ArcAgent.java:193` : approach_all 7, inside_all 3, pattern 1) a été **dérivée des résultats de v9 sur les 12 jeux de développement** (commentaire 190-191). C'est une connaissance injectée par le développeur, pas apprise en ligne.

### 1.8 Découverte de but
- **Où.** `GoalGrammar` et `ArcAgent.planV6` (455-472) : parmi `candidates` (51-56) testables, indice de Weitzman (score − log longueur de plan), plan satisfaisant le prédicat testé (`search`, 426-450). `confirmation` (475-480) essaie les actions inertes.
- **Appris.** Quel prédicat, avec quelles couleurs, via les niveaux gagnés. Il n'y a **aucune contrainte de plan** sans victoire observée.
- **Manque.** Un but ne peut être exprimé que par un prédicat de la grammaire ou par le programme LLM. Aucune composition ni quantification apprise (ex. appariement des tailles : voir `NOTE.md` v11, « inexprimable dans la grammaire »).

### 1.9 Planification
- **Où.** Recherche meilleur-d'abord dans l'imagination, `ArcAgent.search` (426-450), avec Dyna (les arêtes observées d'abord, 435-436), dangers appris (`deadly`, 439), budgets `IMAGINE_V5=300`, `PRED_BUDGET=20000`, `TEST_EXPANSIONS=60`. Exploration par frontière dirigée (`CognitiveMap.chooseDirected`, 120-143 : file de but + file de nouveauté, façon LAMA). Replan sur divergence (555-559). `Hedge` (EXP3, 28 lignes) ajuste l'élan ; en v6+ il est uniforme (`learn=false`, `ArcAgent.java:119`).
- **Imposé.** Tous les gains et seuils (`PLAN_GAIN=0.5`, `LAMBDA=0.1`, `UNDO_HORIZON=30`, `GROUPS=5`).

### 1.10 Transfert entre niveaux / jeux
- **Entre niveaux (persiste).** `sharedObjects` (`ArcAgent.java:332-334`), `goalModel` (y compris `lbf`, `fals`, `famCount`), `credit` (338-349, par descripteur `A k` ou `C:<couleur>`), `ArcNet` n°0 (213), `deathTimes`.
- **Par niveau (ne persiste pas).** `maps`, `worlds`, `memories`, `masks`, `startKeys`.
- **Entre jeux.** Aucun code de persistance disque dans les fichiers lus. Seul `LIBRARY` (statique) transfère.
- **Limite.** Tout transfert est lié à la **couleur absolue** (voir 1.5). Si un niveau change de palette, les règles ne s'appliquent plus. `GoalGrammar.family` (82) est la seule abstraction sur les arguments : elle transfère la relation, pas l'instanciation.

### 1.11 Rôle exact d'ArcNet et du LLM
- **ArcNet.** Ce n'est pas un modèle d'effets au sens où le suggère son commentaire. Entrée : 38 traits par action candidate (`clickFeatures`, `ArcAgent.java:215-220`, + crédit) concaténés avec les moyennes par couleur et globale (`inputs`, `ArcNet.java:31-39`). Sorties : P(changement), P(état inédit), P(progrès vers le but). Il ne fait que **réordonner les actions candidates** : groupes de priorité (`CognitiveMap.group`, 59-64) et score de départage `best` (146-153). Il ne génère ni ne teste de règle ; il apprend en ligne, sur les seules transitions exécutées.
- **LLM (v11).** Actif seulement avec `ARC_LLM_BACKEND` (`ArcAgent.java:141`). Rôle : **proposeur de programmes**.
  1. `violation(objs)` pour un but : exécution isolée, certification dure (0 sur toutes les images gagnantes, > 0 sur les non gagnantes), réparation CEGIS (`ROUNDS=3`, `scripts/arc3_llm_goal.py:22, 111-132`).
  2. `step(objs, action)` pour la dynamique : certifié si au moins 70 % des transitions sont reproduites (`DPASS`, 156-167).
  Un programme certifié entre dans un des 8 emplacements `EXT` (`registerExternal`, `GoalGrammar.java:105-115`) avec un facteur de Bayes sur l'image de victoire. La dynamique sert à un plan Python best-first (173-193) dont chaque pas est vérifié (`LlmGoals.same`, `ArcAgent.java:550`).
  Vocabulaire imposé : helpers `inside/touching/dist/of_colour` (55-61) ; objets `{colour,x,y,w,h,n}`.
  Les programmes sont opaques, absolus en couleur, non persistés entre parties, 8 au plus. D'après `experiments/benchmarks/arc3-v11-20261202/NOTE.md` : qwen local 0 à 1 sur 4, et `muse-spark` 4/4 certifiés hors ligne (la vraie règle de ka59, avec appariement des tailles). Je n'ai pas vérifié de résultat en ligne.

## 2. Carte de dépendances fonctionnelles

```
bridge2.py (frame, penult) --> Obs
   |
   +--> CognitiveMap.statusMask/applyMask --> masked frame --> key (état)
   |        |
   |        +--> CognitiveMap.segments --> ObjectModel.Scene --------+
   |        |                                                        |
   |        +--> GoalGrammar.phi (features, 1573+ prédicats) --> Node.phi
   |                                            |
 executed transition (before,cmd,after) --> ArcAgent.learnV5
   |-> ObjectModel.observe -> {Move,Click,Sel,bond,cond,pass2,dead2}
   |-> WorldModel.observe (absolu, par niveau)
   |-> ArcNet.observe (via CognitiveMap.record)
   `-> CognitiveMap.record (arêtes, statut)

predictCombined = pick(WorldModel.predict, ObjectModel.predict)
        |
        v
ArcAgent.search/planV6 <-- GoalGrammar.candidates/score/value
        |                         ^   ^
        |                         |   `-- onWin(distancesTo, phis, won=phi(penult)) , notGoal
        v                         `------ registerExternal <-- LlmGoals.synth <-- arc3_llm_goal.py
 plan --> CognitiveMap.choose/chooseDirected (frontière; ArcNet.predict, epistemic)
```

## 3. Points d'extension minimaux pour une couche « schémas relationnels à variables »

Sans pile parallèle, en réutilisant les chemins existants :

1. **`ObjectModel.observe` (191-201), journal d'événements.** C'est le seul point où `delta`, `disp`, `S`, `S2` coexistent. Y émettre un enregistrement typé (action, rôles liés aux objets, deltas d'attributs) dans une liste attachée à `sharedObjects`. C'est la matière première de l'anti-unification. Elle ne coûte aucun modèle supplémentaire.
2. **Clés de règles `key(a,c)` / `key3` (77, 62) : remplacement de la couleur absolue par une variable.** Les accès `moves.get(key(...))` figurent dans `mover` (85), `predictSimple` (138), `tryMove` (161), `learnSimple` et `recordCausal`. Un schéma = règle dont la clé est une classe d'objets (propriété relationnelle, par exemple « objet qui bouge sous toutes les touches » ou « objet contenu dans un cadre »), avec repli : règle spécifique à la couleur d'abord, schéma ensuite. Provenance et contre-exemples : généraliser les compteurs `Move.stepOk/Fail`, `Click.ok/fail`, `Sel.ok/fail` (50, 54, 70) à des références vers des transitions du journal.
3. **`GoalGrammar` (24-29, 74, 87, 105).** Le prédicat est déjà « relation + arguments couleur ». `family()` et `famCount/famBonus` (82-89) sont un prototype d'abstraction (relation ≠ instanciation). Deux attachements : (a) généraliser `score` et `complexity` (73-74) à des prédicats à variables liés à des rôles (« X inside Y avec taille(Y) = taille(X)+2 ») ; (b) enregistrer un schéma instancié via les emplacements `EXT` / `external` (95-99, 105), voie déjà certifiée et falsifiée (`fals`, `lbf`, `refuted`).
4. **`LLM` / `scripts/arc3_llm_goal.py` : certificateur générique.** `compile_goal`, `run`, `synth` (CEGIS) et `dsynth` (69-79, 111-167) exécutent une hypothèse sur les observations et renvoient des contre-exemples. Ce harnais peut certifier un schéma proposé par n'importe quelle source (anti-unification, LLM).
5. **`CognitiveMap` et `synthesizeDynamics` (`ArcAgent.java:145-153`).** C'est déjà un lecteur d'épisodes (before, cmd, after) à partir des nœuds. Il convient comme source d'exemples et de contre-exemples pour un schéma, et `failBefore/After` (144) comme file de contre-exemples.
6. **`ArcAgent.pick` / `predictCombined` (356-361) : arbitrage prédictif.** Un schéma est un candidat de plus dans la compétition par précision. Sa valeur est mesurée exactement comme celle des autres modèles (`absOk/objOk`) et il ne s'impose que s'il prédit mieux.
7. **Persistance entre niveaux.** `sharedObjects` et `goalModel` persistent déjà (`ArcAgent.java:332-334, 111`). Un registre de schémas à cet endroit hérite du transfert entre niveaux.

## 4. Lacunes prioritaires
- Aucune variable : couleurs absolues partout (règles, prédicats, programmes LLM).
- Aucun événement ni identité persistante comme objet de première classe.
- Aucun stockage avec provenance d'une règle (juste des compteurs), donc pas de contre-exemple instanciable.
- La grammaire de but et les familles de règles sont fournies par le développeur. La seule connaissance « transférée » entre jeux est `LIBRARY`, dérivée des mêmes jeux de développement.
- Aucune persistance entre parties dans les fichiers lus. `ArcNet` n'est pas un modèle de transition.
- Risque de circularité : les jeux `arc3_gen.py` (générés par des compositions dynamique+but fixées par le développeur) et la grammaire partagent un vocabulaire. Je n'ai pas lu le générateur au-delà de l'en-tête, donc ce point reste à vérifier.
