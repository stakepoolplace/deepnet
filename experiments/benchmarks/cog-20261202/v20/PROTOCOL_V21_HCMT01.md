# PROTOCOLE V21 — HCMT-01 : utilité d'une hiérarchie conceptuelle (instrument et plan expérimental) — 2026-12-07
**Non gelé, non lancé.** Préparé pour la directive « V21 — Convergence architecturale », §20–§22.
- Le modèle (`fr.rcrn.icl.Hcmt`) est implémenté séparément.
- Ce document définit l'instrument, les conditions, les contrôles, les mesures de vérification conceptuelle et un pilote borné avec portes d'évaluabilité et d'arrêt.
- Une amélioration de performance n'est **jamais**, à elle seule, une preuve d'émergence conceptuelle.

## 1. Questions
1. **Utilité.** Une hiérarchie (niveau 0 jetons → niveau 1 unités) améliore-t-elle, à paramètres, données et calcul appariés :
   - la prédiction à plusieurs échelles ;
   - la composition fonctionnelle ;
   - la récupération associative au niveau des unités ;
   - la généralisation (combinaisons retenues, structures plus longues, nouvelles réalisations, nouveau monde) ?
2. **Contribution de chaque mécanisme** : prédiction conceptuelle, TREE, influence descendante, récupération REL, projections contextuelles.
3. **Concepts.** Les unités du niveau 1 se comportent-elles comme des concepts (§6) : identité fonctionnelle, stabilité, sensibilité au contexte, substituabilité, réutilisation, usage effectif par le niveau supérieur ?

## 2. Instrument `HcmtWorld`
Code : `src/main/java/fr/rcrn/icl/HcmtWorld.java`. Contrôles : `HcmtWorldTest` (31 contrôles × 4 mondes, `hcmt/selftest-hcmtworld.txt`) ; références : `hcmt/references-hcmtworld.txt`. Classes : `/tmp/icl-rel62`.

### 2.1 Monde (graine de monde ≠ graine d'initialisation)
- **Jetons** (vocabulaire 28) : 16 lettres (0–15), 6 états (16–21), BOS 22, Q 23, SEP 24, 3 jetons de contexte (25–27).
- **12 unités fonctionnelles** (fid). Chacune a :
  - une **fonction affine** sur Z6, x → s·x + b avec s ∈ {1, 5} : les 12 fonctions affines, permutées par monde ; 72/144 paires ordonnées dépendent de l'ordre ;
  - un **attribut par contexte** (3 contextes × 3 valeurs, partitions équilibrées propres à chaque contexte, triplets distincts). C'est le support des projections multidimensionnelles : 30/66 paires d'unités changent de relation de similarité entre deux contextes ;
  - **1 ou 2 réalisations** : 16 mots de 2–4 lettres, code sans préfixe, donc segmentation unique mais **non marquée**. Quatre unités ont deux synonymes, ce qui permet de tester la substituabilité.
- **Retenues par monde** : 12 bigrammes fonctionnels ordonnés et 6 paires (contexte, sonde), jamais présents en TRAIN.

### 2.2 Types d'épisodes (la réponse est lue à `queryPos`, dernière position, jeton Q)
| type | forme | réponse | mécanisme sollicité |
|---|---|---|---|
| COMP | BOS x0 w1…wk Q | état final (0–5) | segmentation, composition ordonnée |
| ASSOC | BOS (k v SEP \| d SEP)* kq Q | fid de la valeur associée | récupération associative au niveau des unités (associations nouvelles à chaque épisode, distracteurs) |
| CTX | BOS CTXc p SEP u1…un Q | fid du seul candidat partageant l'attribut du contexte c | projection contextuelle, identité conservée |
| ASSOC_COMP | BOS (k v SEP)* x0 kq1…kqn Q | composition des fonctions associées aux clés | récupération + composition |

Les réalisations sont tirées indépendamment à chaque occurrence. Une clé peut apparaître sous un synonyme à la requête : la substituabilité est alors exigée.

### 2.3 Splits
| split | contenu |
|---|---|
| TRAIN, VAL | même distribution. COMP k ≤ 5 ; ASSOC 2–4 paires, ≤ 1 distracteur ; CTX 3 candidats ; ASSOC_COMP 2–3 paires, 1–3 clés. VAL contient environ 17 % d'épisodes identiques à TRAIN (épisodes courts) : rapporter aussi VAL hors TRAIN. |
| TEST_COMBOS | chaque composition contient ≥ 1 bigramme retenu ; chaque CTX une paire retenue. Fuite vers TRAIN : 0/2000. |
| TEST_STRUCT | COMP 7–9 unités ; ASSOC 6–8 paires, 2 distracteurs ; CTX 5 candidats ; ASSOC_COMP 4 paires, 4–6 clés. Fuite : 0/2000. |
| NEW_REALIZ | mêmes fonctions et attributs, toutes les réalisations nouvelles (0/16 mot commun) : réutilisation des concepts sous une nouvelle forme. |
| NEW_WORLD | monde entièrement indépendant (fonctions, attributs, mots, retenues) : transfert. |

Mondes : **0 = développement** ; **1, 2, 3 = confirmation**. NEW_WORLD et NEW_REALIZ sont dérivés de façon déterministe de la graine du monde. Aucune partition réservée du dépôt n'est utilisée : ARC, cogd, C1–C4 et le split de test 9–11 d'un autre générateur restent intacts.

### 2.4 Interface consommée par le modèle
```java
public final class HcmtWorld {
  public enum Split { TRAIN, VAL, TEST_COMBOS, TEST_STRUCT, NEW_REALIZ, NEW_WORLD }
  public HcmtWorld(long worldSeed);
  public Episode gen(Random r, Split split);                 // type tiré (TEST_COMBOS : COMP/CTX/ASSOC_COMP)
  public Episode gen(Random r, Split split, String kind);   // kind ∈ {COMP, ASSOC, CTX, ASSOC_COMP}
  public Episode[] orderPair(Random r, Split s);            // contrefactuel d'ordre (COMP), réponses différentes
  public Episode[] contextPair(Random r, Split s);          // même sonde et mêmes candidats, autre contexte, autre réponse
  public HcmtWorld worldFor(Split s); public HcmtWorld newWorld(); public HcmtWorld newRealiz();
  public int vocab();      // 28
  public int nUnits();     // 12
  public int nAnswers();   // 12 (les états 0–5 sont inclus)
  public int apply(int fid, int x);
  public static final class Episode {
    public int[] tokens, nextTokenTargets;            // observables ; nextTokenTargets[queryPos] = −1
    public int[] unitEnds, unitIds, wordIds, conceptTargets, fseq;   // PRIVILÉGIÉS
    public int[] state;                               // conséquences observées (−1 sinon) : supervision à déclarer
    public int queryPos, answer, context, x0; public String kind; public Split split;
  }
}
```
- `unitEnds` vaut 1 à la fin de chaque segment ; un jeton spécial est un segment singleton.
- `unitIds` : fid par jeton, −1 pour les jetons spéciaux.
- `conceptTargets` : à la fin d'un mot, le fid du mot suivant s'il est adjacent.
- `state` : état après chaque unité de COMP ou ASSOC_COMP, et x0 à sa position.

### 2.5 Références (monde 0 ; mondes 1–3 analogues, `references-hcmtworld.txt`)
- **Solveur symbolique exact** : 1,000 sur tous les splits, tous les types et les 4 mondes. Il relit les jetons seuls, plus le lexique.
- **Meilleure référence simple, tous types confondus** (hasard, majorité, copie, dernière unité, n-gramme 3, mémoriseur, sac d'unités) :
  - TRAIN / VAL : 0,35–0,37, atteint par le sac d'unités. C'est une mémorisation qui connaît déjà les unités.
  - TEST_COMBOS : 0,22–0,30.
  - TEST_STRUCT : 0,16.
  - NEW_REALIZ : 0,34–0,36.
  - NEW_WORLD : 0,29–0,31.
- **Maxima par type** sur les 4 mondes :
  - COMP : sac d'unités 0,59–0,60 en TRAIN/VAL/NEW_REALIZ ; 0,28 sur TEST_COMBOS ; 0,19 sur TEST_STRUCT.
  - CTX : « sans contexte » (lexique et attribut du contexte 0, donc privilégié) 0,47–0,64. C'est le plafond d'une stratégie qui ignore le contexte.
  - ASSOC_COMP sur TEST_COMBOS : copie de x0 0,41. Certains bigrammes retenus sont des involutions répétées, d'où un retour à x0.
  - ASSOC : ≤ 0,27.
- **Seuils dérivés de ces références, fixés AVANT tout entraînement.**
  - Un résultat n'est « au-dessus des raccourcis » que s'il dépasse de **+0,20** la meilleure référence simple **du même type et du même split**, maximum sur les 4 mondes.
  - Pour CTX, il faut en plus que les paires contrefactuelles de contexte soient cohérentes à ≥ 0,80.

## 3. Conditions (feuille de route, pas une autorisation de tout lancer)
| bras | description |
|---|---|
| H0 | Transformer plat causal (REL), sur les jetons |
| H1 | hiérarchique (niveau 0 → niveau 1 sur unités) **sans** prédiction conceptuelle ; seule la réponse et la prédiction des jetons entraînent |
| H2 | H1 + prédiction propre au niveau 1 (prochaine unité, contrastive avec cible EMA, et conséquences fonctionnelles) |
| H3 | H2 + composition TREE des unités (état fonctionnel récursif) |
| H4 | H3 + interactions descendantes (attention croisée causale niveau 1 → niveau 0) |
| H5 | H4 + récupération associative REL au niveau 1 |
| H6 | H5 + projections conceptuelles contextualisées |

Chaque bras est déclinable en **unités fournies** (frontières `unitEnds` données, privilégiées) et **unités découvertes**. Pour les unités découvertes, trois cas à ne pas confondre :
- **N2** : modèle de langage neuronal et règle de découpage conçue, sur les flux de lettres TRAIN ;
- **N3** : règle de découpage apprise par la cohérence d'exécution ;
- **imitation** d'une règle existante.

`unitIds` et `conceptTargets` ne sont **jamais** fournis au modèle, sauf dans un bras « contrôle privilégié » rapporté à part.

## 4. Contrôles
- **Paramètres** : la largeur de H0 est ajustée pour égaler le total de chaque bras hiérarchique à ±5 %. Les nombres sont rapportés.
- **Données** : même flux d'épisodes, mêmes graines d'épisodes, et donc mêmes **exemples uniques** pour tous les bras. Le nombre d'épisodes uniques et de répétitions est rapporté.
- **Mises à jour et lot** identiques ; coût mesuré en secondes et en compositions TREE. Si un bras coûte plus de 1,5 fois H0, une variante H0 au même calcul est ajoutée.
- **Information privilégiée** déclarée par bras :
  - frontières fournies ;
  - supervision des conséquences (`state`) ;
  - objectifs intermédiaires choisis par le concepteur (comme M3 de MLC-GEN2).
- **Objectifs** indépendamment désactivables. Les gradients sont vérifiés par composante, y compris vers le segmentateur pour les unités découvertes, afin d'éviter le défaut de SEG-03. Pour une décision discrète, le signal de sélection ou de REINFORCE est vérifié.
- **Graines** : monde (0 en développement, 1–3 en confirmation) et initialisation (101–103) distinctes et rapportées.

## 5. Vérification conceptuelle (§22), mesurée à l'évaluation seulement
La vérité privilégiée du générateur n'est utilisée que pour **mesurer**.
| propriété | mesure opérationnelle | critère indicatif |
|---|---|---|
| identité fonctionnelle | sonde linéaire fid ← vecteur de niveau 1 sur des **mots tenus à part** ; synonymes plus proches entre eux qu'avec les autres unités | sonde ≥ 0,90 ; rang du synonyme = 1 dans ≥ 3/4 des cas |
| stabilité | variance du vecteur d'identité d'une unité entre contextes et positions, comparée à la variance inter-unités | rapport ≤ 0,2 |
| sensibilité au contexte | `contextPair` : la réponse suit le contexte ; la similarité projetée suit `attr[·][c]` (corrélation des matrices de similarité) | cohérence ≥ 0,80 ; corrélation avec le contexte courant > corrélation avec les autres contextes |
| substituabilité | remplacer un mot par son synonyme (jetons), ou transplanter le vecteur de niveau 1 d'un synonyme | réponse inchangée ≥ 0,95 |
| causalité de l'unité | transplanter le vecteur d'une **autre** unité | la réponse suit la fonction de l'unité transplantée ≥ 0,80 (COMP) |
| capacité prédictive | prédiction de la prochaine unité et des conséquences au niveau 1, comparée au bigramme de fid | au-dessus du bigramme |
| réutilisabilité | NEW_REALIZ : niveaux ≥ 1 et TREE gelés, seul le niveau 0 réappris ; budget pour atteindre le critère, comparé à l'apprentissage complet | coût réduit |
| compositions inédites | TEST_COMBOS, TEST_STRUCT par type | > référence + 0,20 |
| usage effectif | **neutralisation** du niveau 1 (vecteurs moyens) ; **permutation** des vecteurs de niveau 1 dans l'épisode (ASSOC : la réponse suit la permutation) ; **détection de contournement** : ablation du chemin direct niveau 0 → sortie, comparée à l'ablation du niveau 1 | chute ≥ 0,30 à la neutralisation ; la permutation est suivie |
| effondrement | rang effectif et variance des vecteurs de niveau 1, sonde fid, collisions | rang effectif ≥ 6 ; aucune collision de fid |

**Composition temporaire et acquisition cumulative sont distinctes.**
- Un état TREE calculé dans un épisode est une **composition temporaire**.
- Une **acquisition** suppose qu'un composé devienne une unité de bibliothèque réutilisée **dans d'autres épisodes**, et que cette réutilisation soit mesurée (coût d'apprentissage, NEW_REALIZ, transfert).
- Le pilote HCMT-01 ne teste que la première. La seconde relève d'un protocole cumulatif ultérieur : mélange, séquentiel, cumulatif, cumulatif + rejeu, à exemples, mises à jour et calcul contrôlés, comme ACQ-EXT3.

## 6. Sous-ensemble minimal recommandé (pilote)
**H0 vs H2 vs H3, avec unités fournies**, puis **H2 avec unités découvertes (N2)**.
- H0 → H2 isole l'apport de la hiérarchie avec prédiction propre.
- H2 → H3 isole l'apport de la composition TREE.
- Unités fournies puis découvertes sépare l'architecture de la segmentation.
- H1 ne s'ajoute que si H2 > H0, pour attribuer l'effet à la prédiction conceptuelle plutôt qu'à la structure.
- H4, H5 et H6 viennent ensuite, un à la fois.

### 6.1 Phase A : développement (monde 0, graine 101)
- Budget par bras : premier passage à ≥ 0,95 sur VAL hors TRAIN (moyenne des types, évaluation toutes les 500 mises à jour, deux évaluations consécutives). B = 1,5 × maximum, arrondi au 500 supérieur, borné à [3 000, 24 000].
- Si un bras ne maîtrise pas, B = 24 000 et le bras est déclaré « limité par l'apprentissage ».

### 6.2 Phase B : confirmation
3 mondes × 3 graines × bras du sous-ensemble, au budget B. **Toutes** les exécutions sont rapportées ; les résultats conditionnels (parmi les exécutions qui maîtrisent VAL) sont rapportés séparément.

### 6.3 Portes d'évaluabilité
- **G0, instrument** (satisfaite) : solveur exact 1,000 ; fuite 0 ; références consignées.
- **G1, apprenabilité** : au moins un bras atteint ≥ 0,90 sur VAL hors TRAIN dans le monde 0. Sinon le pilote est « non évaluable » : instrument trop difficile ou budget insuffisant.
- **G2, plafond** : si H0 atteint ≥ 0,95 sur **tous** les splits de test, aucun bénéfice hiérarchique n'est démontrable sur cet instrument. On arrête et on redéfinit des structures plus difficiles avant toute autre campagne.
- **G3, contournement** : un bras hiérarchique dont la neutralisation du niveau 1 fait chuter de moins de 0,10 n'est pas interprété comme utilisant ses concepts, même s'il est meilleur.

### 6.4 Critères de contribution (à geler avant la phase B)
- **Contribution démontrée** : écart ≥ +0,10 sur le split visé, dans ≥ 7/9 exécutions dans le même sens et ≥ 2/3 par monde. Les splits visés sont TEST_STRUCT et TEST_COMBOS (COMP, ASSOC_COMP) pour H3 − H2, et NEW_REALIZ et TEST_STRUCT pour H2 − H0.
- Sinon : « pas de différence démontrée ».
- Les propriétés §5 sont rapportées pour chaque bras hiérarchique. **Aucune n'est inférée de la seule performance.**

### 6.5 Arrêts
- G1 ou G2 non franchie : arrêt.
- Pas de nouveau bras ni de modification des seuils après observation ; addenda déclarés uniquement.
- Aucune grande campagne intégrée (H4–H6, unités découvertes × mondes multiples) sans validation technique du modèle et sans rapport du pilote.

## 7. Budget de calcul (estimation)
- **Taille des épisodes** : 10–57 jetons en TRAIN, jusqu'à 146 en TEST_STRUCT.
- **Coût d'une exécution** : avec un modèle de d = 64, 2 blocs par niveau, environ 0,2–0,4 M paramètres, et par référence à MLC-GEN2 (environ 145 mises à jour par minute par cœur à distance pour des séquences de 20–60 jetons), une exécution de 6 000 mises à jour prend environ 45–90 minutes. TREE et le niveau 1 multiplient le coût par 1,5 à 2.
- **Phase A** : 4 bras (H0, H2, H3 fournis ; H2 N2), soit environ 4–8 h-cœur.
- **Phase B** : 4 × 9 exécutions, soit environ 40–80 h-cœur, ou environ 6–12 h sur 7 cœurs locaux.
- **Évaluation §5** : environ 10 % du coût d'entraînement.
- L'utilisation du PC distant exige une autorisation explicite de l'utilisateur.
