# PRÉENREGISTREMENT V21 — HCMT FLATCTL : regroupement en unités, unités stables et attention conceptuelle (2026-12-07, nuit)
Rédigé **avant toute exécution** de la campagne. Ce préenregistrement répond à la directive « Fermeture fonctionnelle des concepts, décomposition de HCMT » (§1–§2, priorité 1).
- **Statut : exploratoire** (pilote borné).
- Aucune partition réservée n'est utilisée : ni C1–C4, ni cogd, ni le test du générateur, ni les jeux ARC.
- HcmtWorld : mondes 1–3 × graines 1–2, comme le pilote 1, pour garder un plan apparié.

Les verdicts du pilote 1 (`REPORT_V21_HCMT_PILOT1.md`) et de REP-LOC (`REPORT_V21_HCMT_REPLOC.md`) sont conservés tels quels. Cette campagne ne les révise pas.

## 1. Question
Le pilote 1 montre que la hiérarchie + TREE (D) surpasse le plat + TREE (B du pilote, ici A). Mais D − A change plusieurs choses à la fois :
- (i) le regroupement des états en vecteurs d'unités (moyenne par segment, projection, LayerNorm) ;
- (ii) la nature de ces unités (masque local, 2 blocs de niveau 0 au lieu de 4) ;
- (iii) l'attention conceptuelle entre unités ;
- (iv) l'état final utilisé en résidu (U_last contre C_last).

REP-LOC indique que la composition exige des vecteurs d'unités quasi invariants au contexte, et que le masque local n'est pas nécessaire. Question : **le succès vient-il du regroupement en unités, de leur stabilité, ou de l'attention conceptuelle ?**

## 2. Bras
Pour tous les bras :
- unités `PROVIDED` (frontières exactes fournies : information privilégiée, identique pour tous) ;
- données COMP ;
- perte de jeton + réponse ;
- aucune prédiction conceptuelle (résultat négatif K2 conservé : supprimée partout pour égaliser les objectifs).

| Bras | Spéc. `HcmtRun` | Description | Param. alloués | Param. actifs* | Nœuds/épisode* | ms av.+arr.* |
|---|---|---|---|---|---|---|
| A | `T0` | plat 4 blocs + plongement des frontières + TREE sur les états de fin d'unité (+ U_last). Pilote 1, bras B | 187 790 | 187 208 | 358 | 11,7 |
| B | `T0M` | A, mais TREE sur **moyennes de segment projetées** : lnzF(projF(moyenne des états U du segment))  — même construction que E du niveau 1, sur états contextualisés du plat | 183 822 | 183 240 | 363 | 11,0 |
| C | `H3+local+nocpt+selfc` | D avec attention conceptuelle **restreinte à l'unité elle-même** (masque diagonal) : unités, TREE, paramètres alloués et opérations identiques à D, aucune communication entre unités hors TREE | 184 998 | 150 776 | 516 | 13,5 |
| C′ (secondaire) | `H3+nocpt+selfc` | C sans masque local (unités sur états causaux globaux, 2 blocs) | 184 998 | 150 776 | 373 | 8,2 |
| D | `H3+local+nocpt` | hiérarchie (unités locales, attention conceptuelle 2 blocs REL) + TREE. Pilote 1, bras D | 184 998 | 167 240 | 516 | 13,3 |

\* Mesuré avant exécution par `HcmtRun -Dhcmt.cost=true`, monde 1, graine 1, en séquentiel local :
- « actifs » = éléments des tenseurs ayant reçu un gradient non nul sur 16 épisodes TRAIN d'une graine propre (mesure empirique locale) ;
- les mesures portent sur un modèle jumeau, le modèle entraîné n'est pas touché.

Inactifs déclarés :
- dans tous les bras : `ctx`, `cons0` ;
- dans les bras hiérarchiques : `lv1.bnd`, `lv1.pred`, `lv1.cons`, `lv1.policy`, lignes inutilisées de `lv1.lv` ;
- **dans C et C′ : Q/K et biais REL de l'attention conceptuelle** (softmax sur une seule clé, donc gradient nul par construction).

Conséquence : l'égalité des paramètres alloués entre C et D ne signifie pas une égalité des paramètres actifs. L'écart, environ 16 000, est rapporté.

Contrôles techniques (`hcmt/selftest-hcmt-flatctl.txt`, 27/27) :
- B : unité = lnzF(projF(moyenne)) exacte, causalité, intervention sans TREE active ;
- C : C_j indépendant des autres unités (écart 0,0), D en dépend (témoin) ;
- différences finies sur projF, s0, lv1.st, lv1.tree ;
- pas d'Adam déterministe.

Non-régression : HcmtTest 42/42, HcmtJointTest 16/16, HcmtIdiomTest 20/20. A et D reproduisent bit à bit le pilote 1 à 500 mises à jour (monde 1, graine 1).

Plan : 5 bras × 3 mondes × 2 graines = **30 exécutions**. Lot 16, lr 1e-3 (préchauffage 100), **4 000 mises à jour**, évaluation toutes les 500 : budget identique au pilote 1, non modifié. A et D sont réexécutés (pas de réutilisation des journaux du pilote pour les verdicts). Leur identité au pilote est vérifiée et rapportée comme contrôle technique.

## 3. Mesures
- **Apprenabilité** : TRAIN/COMP final. **Évaluable** si TRAIN/COMP ≥ 0,90 (règle G1 du pilote).
- **Principale** : VAL/COMP final (FINAL_PAR_TYPE, 200 épisodes).
- **Généralisation** : TEST_COMBOS/COMP et TEST_STRUCT/COMP.
- On rapporte séparément « non apprenable » (TRAIN < 0,90) et « appris mais ne généralisant pas » (TRAIN ≥ 0,90, TEST_STRUCT bas).
- **Secondaires** :
  - interventions (sans TREE ; neutralisation et seule dernière unité, hiérarchiques) ;
  - substitution (avec la limite R5 de l'audit Codex : un modèle constant satisfait « réponse inchangée sous synonyme », donc ce n'est pas une preuve d'identité) ;
  - REPDIAG (hiérarchiques ; sonde d'unité appliquée à la sortie de TREE, cos même mot, contamination) ;
  - ligne COUT ; secondes ; maîtrise (≥ 0,95 VAL).

## 4. Contrastes (appariés par monde × graine, n = 6)
Critère de soutien (identique au pilote 1) :
- moyenne ≥ +0,10 **et** ≥ 5/6 paires positives ;
- sur VAL/COMP **et** sur TEST_STRUCT/COMP.

Autres règles :
- Un contraste n'est interprété que si au moins un des deux bras est évaluable dans ≥ 4/6 exécutions ; sinon il est « non évaluable ».
- Si |moyenne| ≤ 0,03 et que les deux bras sont évaluables : « pas de différence détectée », ce qui n'est pas une équivalence.
- Intervalles bootstrap : paires, 10 000 tirages.

| Contraste | Question |
|---|---|
| **G1 = B − A** | regroupement en unités projetées, dans le plat |
| **G2 = C − B** | unités de la hiérarchie traitées séparément contre unités du plat. Confondus et déclarés : masque local, profondeur 2+2 contre 4, résidu C_last (dernière unité seule) contre U_last |
| **G3 = D − C** | attention conceptuelle entre unités, à unités, TREE, paramètres alloués et opérations identiques |
| D − B (rapporté) | hiérarchie complète contre plat à unités projetées |
| C − C′ (secondaire) | masque local en l'absence d'attention entre unités |

## 5. Règles d'interprétation (fixées avant observation)
1. **Le regroupement explique le succès** si :
   - B est évaluable dans ≥ 4/6 exécutions ;
   - G1 est soutenu ;
   - |D − B| ≤ 0,03 sur VAL et sur TEST_STRUCT.

   Ce sera rapporté explicitement comme une propriété de la construction d'unités, **sans** démontrer l'utilité propre de l'attention hiérarchique.
2. **L'attention conceptuelle contribue** si G3 est soutenu.
3. **Les unités de la hiérarchie suffisent sans attention entre unités** si :
   - C est évaluable dans ≥ 4/6 exécutions ;
   - |D − C| ≤ 0,03 sur VAL et TEST_STRUCT.

   L'avantage de D sur le plat sera alors attribué à la construction des unités (G2), pas à l'attention conceptuelle.
4. Tout autre motif est rapporté tel quel, sans attribution unique.
5. Pas de nouveau bras ni de seuil modifié après observation sans addendum déclaré.

## 6. Exécution
- **Classes** : `/tmp/icl-rel76` (local) et `C:\gw01run\tmp\icl-rel76r` (PC de Gabin, compilées depuis les mêmes sources). Empreintes dans `hcmt/flatctl/freeze.txt`.
- **Calcul** :
  - en local : ≤ 5 processus, priorité inchangée ;
  - sur le PC de Gabin (autorisé par l'utilisateur) : ≤ 4 processus, priorité BelowNormal.
- **Options** : `-Dhcmt.cost=true -Dhcmt.repdiag=true`. Sur le PC distant, les millisecondes de la ligne COUT sont mesurées sous charge et donc seulement indicatives ; la référence de calcul est la mesure locale séquentielle du tableau §2.
- **Fichiers** :
  - journaux : `hcmt/flatctl/<bras>_w<monde>_s<graine>.log` ;
  - analyse : `hcmt/flatctl/analyse.py` ;
  - rapport : `REPORT_V21_HCMT_FLATCTL.md`.
