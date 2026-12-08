# V21 — HCMT JOINT, étape 0 : apprenabilité séparée de chaque type (2026-12-08, 1 h 30)
Préenregistrement : `PREREGISTRATION_V21_HCMT_JOINT_STEP0.md`, gel `hcmt/joint0/freeze.txt`.
- **Statut : diagnostic** : monde 0 de développement, graine 1, frontières PROVIDED, 6 000 mises à jour par type, classes `/tmp/icl-rel78`.
- 8 exécutions, journaux et points de contrôle dans `hcmt/joint0/`.
- Aucune modification pendant la campagne.

## 1. Maîtrise par type (règle §3 : premier VAL ≥ 0,95)
| Type | H5+local : M_k | VAL final | TEST_STRUCT | T0 : M_k | VAL final | TEST_STRUCT |
|---|---|---|---|---|---|---|
| COMP | **2 500** | 0,995 | 0,895 | **non maîtrisé** (max 0,567) | 0,485 | 0,190 |
| ASSOC | **2 000** | 1,000 | 0,795 | **4 500** | 0,995 | 0,940 |
| CTX | **1 000** | 1,000 | 1,000 | **1 000** | 1,000 | 0,970 |
| ASSOC_COMP | **non maîtrisé** (max 0,293) | 0,245 | 0,200 | **non maîtrisé** (max 0,287) | 0,230 | 0,220 |

**Courbes VAL** (toutes les 500 mises à jour, de 500 à 6 000) :

| Exécution | Valeurs |
|---|---|
| H5 COMP | 0,26 · 0,30 · 0,51 · 0,70 · **0,97** · 1,00 … 0,99 |
| H5 ASSOC | 0,29 · 0,38 · 0,75 · **0,99** · 0,99 … 1,00 |
| H5 CTX | 0,91 · **0,99** · 0,99 · 1,00 … |
| H5 ASSOC_COMP | 0,16 · 0,23 · 0,17 · 0,13 · 0,18 · 0,20 · 0,24 · 0,23 · 0,25 · 0,19 · 0,23 · 0,29 |
| T0 COMP | 0,23 · 0,31 · 0,27 · 0,29 · 0,44 · 0,43 · 0,44 · 0,48 · 0,52 · 0,46 · 0,48 · 0,57 |
| T0 ASSOC | 0,27 · 0,40 · 0,37 · 0,43 · 0,31 · 0,32 · 0,69 · 0,93 · **0,97** · 1,00 … |
| T0 CTX | 0,83 · **0,98** · 1,00 … |
| T0 ASSOC_COMP | 0,15 … 0,29 (pas de tendance nette) |

## 2. Application des règles préenregistrées
- **B_tot** (H5+local, types maîtrisés) = 2 500 + 2 000 + 1 000 = **5 500 mises à jour**, déjà un multiple de 500. C'est le budget conjoint de référence pour J0–J5, préentraînements compris.
- **ASSOC_COMP n'est pas maîtrisé seul**, ni par H5+local ni par T0. Il est donc « non apprenable par ces architectures à ce budget ».
  - Aucune conclusion de « coopération » ne sera tirée de J0–J5 pour ce type.
  - On rapportera seulement la juxtaposition ASSOC + COMP.
- **Pour T0**, COMP n'est pas maîtrisé seul. C'est cohérent avec le pilote 1 et FLATCTL. COMP est exclu des comparaisons conjointes de T0.
- Les comparaisons J0–J5 porteront donc sur **COMP, ASSOC et CTX** pour H5+local. T0 n'y entre que pour ASSOC et CTX.

## 3. Interventions (baisse de VAL ; « neutralisation » = neutralisation de **contenu**, audit D3)
| Exécution | neutralisation | seule dernière unité | sans TREE | sans lecture assoc. | sans descendant | cohérence contrefactuelle CTX |
|---|---|---|---|---|---|---|
| H5 COMP | 0,250 | 0,253 | **0,283** | −0,015 | 0,000 | — |
| H5 ASSOC | 0,173 | 0,173 | 0,007 | **0,035** | 0,000 | — |
| H5 CTX | 0,170 | 0,170 | 0,013 | **0,110** | 0,000 | **1,000** |
| H5 ASSOC_COMP | −0,033 | −0,013 | −0,003 | −0,005 | 0,000 | — |
| T0 COMP / ASSOC / CTX | — | — | 0,027 / 0,007 / −0,003 | — | — | CTX 0,993 |

## 4. Lecture (diagnostic, une graine, monde de développement)
1. **Le plat témoin apprend ASSOC et CTX, pas COMP.**
   - La difficulté propre à l'architecture plate porte sur la composition, comme dans le pilote 1 et FLATCTL, et non sur l'association ou le contexte.
   - Pour ASSOC, H5+local maîtrise plus tôt (2 000 contre 4 500) mais généralise moins bien à des structures plus longues : TEST_STRUCT 0,795 contre 0,940.
   - Ces écarts sont **non appariés** : H5+local a 225 008 paramètres actifs contre 187 208 pour T0, et un calcul plus lourd (§5). On ne peut pas les attribuer à l'architecture à ressources égales.
2. **La lecture associative REL est peu nécessaire à ASSOC.** La retirer ne coûte que 0,035 sur ASSOC, contre 0,110 sur CTX. ASSOC semble résolu surtout par d'autres chemins, au niveau du jeton ou des unités : il ne s'agit pas d'une récupération associative isolée. C'est une hypothèse, que P6-ASSOC (préenregistré, non lancé) permettra de tester.
3. **Le descendant n'a aucun effet mesurable** (0,000 partout) sur ces types isolés.
4. **ASSOC_COMP n'est appris par aucune des deux architectures.** C'est la combinaison qui échoue, pas les composants. La cause n'est pas identifiée : difficulté intrinsèque, budget, ou ordre « récupérer puis composer ».
5. **Prédiction conceptuelle** : exactitude top-1 0,12–0,18 sur COMP, 0,34 sur CTX. Elle reste sans utilité visible (pas de contraste ici).

## 5. Coûts (lignes `COUT` ; ms mesurées sous charge parallèle, indicatives)
| | Paramètres alloués / actifs | Nœuds par épisode | ms avant + arrière | Secondes par exécution |
|---|---|---|---|---|
| H5+local | 226 190 / 225 008 | 1 287 | 34–44 | 2 123–6 138 |
| T0 | 187 790 / 187 208 | 366 | 13–25 | 1 007–2 430 |

**Défaut d'appariement documenté** (`NOTE_V21_JOINT0_APPARIEMENT_ET_SUITE.md`) :
- T0 est apparié à H3+local, pas à H5+local.
- T0 reste la référence historique.
- Un plat apparié en paramètres actifs **et** en temps mesuré, en exécution seule, sera préparé avant J0–J5. Le nombre de nœuds n'est pas une mesure suffisante du coût.

## 6. Suite (non lancée ; aucune campagne lourde avant l'analyse complète de CLOSURE/STAB et de MLC-S2 A4)
- J0 (conjoint COMP + ASSOC + CTX, B_tot = 5 500) : nouveau gel, avec le plat apparié.
- Audit des gradients par objectif × type × groupe de paramètres, et compatibilité des représentations :
  - outils indépendants de Codex (`GradientDiagnostics`, `RepresentationDiagnostics`) ;
  - sur **copies** des points de contrôle `hcmt/joint0/*.bin` ;
  - avec une référence de bruit.
- ASSOC_COMP : rapporté comme juxtaposition. Avant toute étude de coopération, il faudrait un diagnostic propre, par exemple un curriculum ou un oracle de récupération. Ce n'est pas proposé à ce stade.
