# V21 — HCMT FLATCTL : regroupement en unités, unités stables et attention conceptuelle (2026-12-07, nuit)
Préenregistrement : `PREREGISTRATION_V21_HCMT_FLATCTL.md`, gelé avant exécution (`hcmt/flatctl/freeze.txt`).
- **Statut : exploratoire** (pilote borné). 30 exécutions : 5 bras × mondes 1–3 × graines 1–2, COMP, unités PROVIDED, 4 000 maj.
- Analyse préenregistrée : `hcmt/flatctl/analyse.py` → `analyse.txt`.
- Calcul : local (≤ 5 processus) et PC de Gabin (4 processus, BelowNormal).

Les verdicts du pilote 1 et de REP-LOC restent inchangés.

**Contrôle technique.** A et D reproduisent le pilote 1 **bit à bit**, à 500 mises à jour, dans 12 exécutions sur 12.

## 1. Résultats
| Bras | Description | TRAIN | VAL | TEST_COMBOS | TEST_STRUCT | évaluable | maîtrise (maj.) | sans TREE (baisse) | param. actifs / alloués |
|---|---|---|---|---|---|---|---|---|---|
| A `T0` | plat + TREE sur états de fin d'unité | 0,458 | 0,469 | 0,257 | 0,159 | 0/6 | — | 0,014 | 187 208 / 187 790 |
| B `T0M` | plat + TREE sur moyennes de segment **projetées** | 0,619 | 0,613 | 0,420 | 0,268 | 0/6 | — | 0,102 | 183 240 / 183 822 |
| C `H3+local+nocpt+selfc` | unités de la hiérarchie + TREE, **sans attention entre unités** | 0,994 | 0,989 | 0,978 | 0,924 | 6/6 | 2 000–4 000 | 0,287 | 150 776 / 184 998 |
| C′ `H3+nocpt+selfc` | C sans masque local | 0,826 | 0,823 | 0,682 | 0,524 | 2/6 | 2 exécutions | 0,204 | 150 776 / 184 998 |
| D `H3+local+nocpt` | hiérarchie complète | 0,995 | 0,998 | 0,986 | 0,935 | 6/6 | 2 500–3 500 | 0,274 | 167 240 / 184 998 |

**Par exécution** (TRAIN / VAL / TEST_STRUCT, dans l'ordre w1s1 w2s1 w3s1 w1s2 w2s2 w3s2) :

| Bras | w1s1 | w2s1 | w3s1 | w1s2 | w2s2 | w3s2 |
|---|---|---|---|---|---|---|
| A | 0,50/0,47/0,20 | 0,45/0,57/0,17 | 0,51/0,42/0,15 | 0,46/0,42/0,12 | 0,44/0,52/0,21 | 0,41/0,44/0,12 |
| B | 0,65/0,62/0,27 | 0,52/0,57/0,30 | 0,64/0,56/0,34 | 0,54/0,53/0,30 | 0,73/0,78/0,18 | 0,65/0,63/0,22 |
| C | 1,00/0,99/0,99 | 0,99/0,98/0,77 | 1,00/1,00/0,97 | 1,00/0,99/0,97 | 1,00/1,00/0,98 | 0,99/0,99/0,88 |
| C′ | 0,70/0,73/0,35 | 0,86/0,87/0,50 | 0,83/0,79/0,33 | 1,00/1,00/0,96 | 0,98/0,97/0,73 | 0,60/0,60/0,30 |
| D | 1,00/1,00/0,99 | 0,98/1,00/0,85 | 1,00/1,00/0,94 | 1,00/1,00/0,99 | 1,00/1,00/1,00 | 1,00/0,99/0,85 |

**Apprenabilité contre généralisation**

| Bras | Non apprenables (TRAIN < 0,90) | Appris, TEST_STRUCT ≥ 0,80 | Appris, mauvaise généralisation |
|---|---|---|---|
| A | 6 | — | — |
| B | 6 | — | — |
| C | — | 5 | 1 (w2s1 : 0,77) |
| C′ | 4 | 1 | 1 |
| D | — | 6 | — |

Les échecs des plats sont donc des échecs d'**apprentissage**, non de généralisation.

**Coûts** (mesure locale séquentielle avant exécution, `-Dhcmt.cost`) :

| Bras | ms par épisode (avant + arrière) | Nœuds du ruban | Secondes par exécution | Inférence |
|---|---|---|---|---|
| A | 11,7 | 358 | 522 | ≈ 2 ms par épisode pour tous les bras (pilote 1) |
| B | 11,0 | 363 | 510 | idem |
| C | 13,5 | 516 | 579 | idem |
| C′ | 8,2 | 373 | 375 | idem |
| D | 13,3 | 516 | 588 | idem |

C et D ont le **même calcul** et les **mêmes paramètres alloués**. Mais C a environ 16 500 paramètres actifs de moins : Q, K et biais REL de l'attention conceptuelle reçoivent un gradient nul, puisque le softmax porte sur une seule clé.

## 2. Contrastes préenregistrés (appariés, n = 6)
| Contraste | VAL | TEST_STRUCT | Verdict |
|---|---|---|---|
| **G1 = B − A** (regroupement projeté dans le plat) | +0,144 [0,078 ; 0,205], 6/6 | +0,108 [0,047 ; 0,164], 5/6 | **non évaluable** : ni A ni B n'apprend TRAIN |
| **G2 = C − B** (unités de la hiérarchie traitées séparément contre unités du plat) | +0,376 [0,306 ; 0,431], 6/6 | +0,657 [0,572 ; 0,732], 6/6 | **soutenu** |
| **G3 = D − C** (attention conceptuelle entre unités) | +0,008 [0,004 ; 0,013], 5/6 | +0,011 [−0,016 ; 0,042], 3/6 | **pas de différence détectée**, ce qui n'est pas une équivalence |
| D − B (rapporté) | +0,384 | +0,667 | soutenu |
| C − C′ (secondaire : masque local sans attention) | +0,166 [0,060 ; 0,278], 5/6 | +0,400 [0,199 ; 0,573], 6/6 | soutenu |

## 3. Règles d'interprétation (§5 du préenregistrement)
| Règle | Énoncé | Résultat |
|---|---|---|
| 1 | Le regroupement explique le succès | **non** |
| 2 | L'attention conceptuelle contribue | **non** |
| 3 | Les unités de la hiérarchie suffisent sans attention entre unités | **oui** |

Détail :
- Règle 1 : B n'est évaluable dans aucune exécution, et D − B = +0,38.
- Règle 2 : G3 n'est pas soutenu.
- Règle 3 : C est évaluable dans 6/6 exécutions, et |D − C| ≤ 0,03 sur VAL et sur TEST_STRUCT.

**Conclusion préenregistrée.** Sur cet instrument, l'avantage de la hiérarchie sur le plat vient de la **construction des unités** :
- unités calculées sur leur propre segment (masque local) ;
- chaque unité traitée isolément par les blocs du niveau conceptuel ;
- composition par TREE.

Il ne vient **pas** de l'attention conceptuelle entre unités, dont l'utilité propre n'est **pas démontrée** ici. Ce n'est pas un échec du projet : la construction d'unités est une propriété de l'architecture. Mais ce n'est pas non plus une validation de l'attention hiérarchique.

## 4. Lecture (exploratoire)
1. **Le regroupement seul, appliqué à des états contextualisés, ne suffit pas.**
   - Moyenner et projeter les états du plat (B) aide un peu : +0,14 VAL, et l'intervention « sans TREE » coûte 0,10 contre 0,01 pour A.
   - Ces unités restent contextualisées : chaque état du plat voit tout le préfixe. Le plat n'apprend pas TRAIN.
   - C'est cohérent avec REP-LOC : TREE exige des vecteurs d'unités quasi invariants au contexte.
2. **Sans attention entre unités, le masque local devient nécessaire** : C − C′ = +0,40 TEST_STRUCT, et C′ n'est évaluable que 2/6.
   - REP-LOC trouvait au contraire que le masque local n'était pas nécessaire (L1′ = L0) **avec** attention conceptuelle.
   - Interprétation possible, non testée : l'attention entre unités sert surtout à **compenser** la contamination contextuelle des unités non locales. Une sorte de « décontextualisation » plutôt qu'un raisonnement relationnel.
   - Dans C′, la contamination par le voisin vaut 0,02–0,07 et le cos même mot 0,88–0,98, contre 1,000 et 0,000 avec le masque local.
3. **L'état de C le plus simple suffit.** Dans C, la réponse = TREE(unités) + traitement de la seule dernière unité : un compositeur d'unités sans échange entre unités. Il atteint 0,92 sur des structures plus longues que l'entraînement.
4. **Lisibilité des composés et généralisation** (exploratoire, non préregistré ici) : Spearman ρ = 0,81 (p < 10⁻⁴, n = 18 exécutions C, C′, D) entre `sonde_unites_sur_TREE` et TEST_STRUCT. Cette mesure n'est pas indépendante de la corrélation de REP-LOC (même instrument, mêmes mondes). La confirmation préenregistrée est prévue dans CLOSURE/STAB (§4 de `PREREGISTRATION_V21_HCMT_CLOSURE.md`).

## 5. Limites
- Une tâche (COMP), frontières fournies (privilégiées), 6 exécutions par bras, plan monde × graine croisé : ce ne sont pas 6 mondes indépendants.
- G2 confond trois facteurs déclarés :
  - le masque local ;
  - la profondeur, 2 + 2 blocs par unité contre 4 blocs ;
  - le résidu C_last (dernière unité seule) contre U_last.

  C′ isole en partie le premier.
- L'attention conceptuelle pourrait être utile sur des tâches relationnelles (ASSOC, CTX, ASSOC_COMP) que FLATCTL ne teste pas. JOINT et P6ASSOC permettront de le regarder.
- Les millisecondes des lignes `COUT` des exécutions distantes et parallèles ne sont qu'indicatives.

## 6. Conséquences pour la suite (proposées, non lancées)
- CLOSURE/STAB : préenregistré, en préparation. La référence D reste la configuration hiérarchique. On pourrait ajouter C comme bras « sans attention » dans une campagne ultérieure, via un nouveau préenregistrement.
- Toute revendication d'utilité de l'attention conceptuelle exige un instrument où l'interaction entre unités est **nécessaire** (relations, contexte, références). Le compositeur TREE seul ne suffit pas pour ces tâches.
- Le témoin « attention restreinte à soi » (`+selfc`) devient un contrôle standard des campagnes HCMT.
