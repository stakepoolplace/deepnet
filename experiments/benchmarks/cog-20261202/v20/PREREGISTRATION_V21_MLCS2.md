# Préenregistrement V21 — MLC-S2 : étapes S2–S5 après confirmation de S1 — BROUILLON NON GELÉ (2026-12-07)
**Statut : brouillon.** Il n'est pas gelé, aucun fichier `freeze-*` n'existe, et aucun entraînement n'est lancé. Le gel interviendra après le verdict complet de MLC-GEN2 M0 et la validation de l'utilisateur. Protocole source : `PROTOCOL_V21_MLCS2_S2S5.md`. Directive : « V21 — Convergence architecturale », §3.

Ce document ne modifie aucun préenregistrement ni verdict antérieur (MLC-S, MLC-S1*, MLC-GEN, MLC-GEN2). Aucun seuil antérieur n'est abaissé.

## 0. Règle de choix du régime principal (fixée avant le verdict M0)
- **Si REL M0 satisfait C1, C3 et C4 de MLC-GEN2** : l'objectif principal **P = M0**. La composition est alors étudiée sans objectifs intermédiaires choisis par le concepteur. M3 reste une référence diagnostique.
- **Sinon** : **P = M3** est le régime privilégié. Ses objectifs intermédiaires introduisent un **biais structurel** : prédire le premier élément d'un segment et le mot interrogé, objectifs choisis par le concepteur. Ce biais est rappelé dans chaque conclusion. M0 est gardé comme bras secondaire. **Un échec de M0 n'entraîne pas l'abandon de S2–S5.**
- Le verdict M0 est lu dans `REPORT_V21_MLCGEN2.md`. Le choix est consigné dans `mlcs2/regime.txt` avant le gel.

## 1. Instrument (`fr.rcrn.icl.MlcS2`, classes `/tmp/icl-rel60`)
- **Monde** : Z6, 10 mots primitifs, 6 mots-fonctions, transformations affines ±x + b (mod 6).
- **Variable à chaque épisode** :
  - couleurs des primitives et transformation de chaque mot-fonction (aucune identité de mot n'est apprenable) ;
  - **format de présentation** : F1 « w = c ; », F2 « c = w ; » ou F3 « w c ; » ;
  - ordre des démonstrations.
- **Démonstrations** : toutes les fonctions présentes sont démontrées, 2 fois chacune. Les fonctions inutiles à la requête jouent le rôle de règles distractrices. Aucune démonstration ne porte sur un mot interrogé.
- **Mondes** : réétiquetage des jetons. Monde 0 pour le développement ; mondes 1, 2 et 3 pour la confirmation.
- **Graines** : les graines de monde fixent l'étiquetage ; les graines d'initialisation (101–103) fixent les poids et le flux de données. Les deux sont rapportées séparément.

| Étape | Contenu | Entraînée |
|---|---|---|
| S1 | récupération seule (porte G0) | oui |
| S2 | une transformation appliquée à une association | oui |
| S3 | deux transformations, types TT, TR ou RR | oui |
| S4 | **RT** (externe réflexion, interne translation) | **jamais** |
| S5 | profondeur 2–3, deux requêtes ; **parenthésages diversifiés** (plat, aléatoire, peignes ; enseignement de TREE-01), sémantiquement neutres | oui |
| S5x | profondeur 4 | **jamais** |
| S3 paires retenues | paires de transformations (externe, interne) retenues : 16 paires hors RT, jamais adjacentes à l'entraînement — **contrôle de mémorisation des combinaisons** | **jamais** |
| S5 peigne gauche, profondeur 3 | structure retenue | **jamais** |
| Démonstrations inversées | « w f » au lieu de « f w » | **jamais** |

- **Références** : hasard 0,167 ; majorité ; copie de la couleur du mot interrogé ; copie de la dernière paire ; copie de la sortie de la dernière démonstration de la fonction externe ; solveur énumératif exact.
  - Valeurs contrôlées : toutes les copies sont entre 0,16 et 0,19 sur S2, S3 et S5. Le solveur est à 1,000 sur 5 760 épisodes, y compris les retenus et tous les facteurs.
- **Paires contrefactuelles** :
  - P1 (S2) : démonstrations de la fonction interrogée remplacées par celles d'une autre transformation, réponse différente.
  - P2 (S3) : ordre des deux fonctions échangé. Sur RR, les deux ordres sont entraînés. TR → RT est rapporté à part.

## 2. Modèle et bras
- **Tronc** : celui de MLC-GEN2, 4 blocs, D = 64, 4 têtes, environ 205 000 paramètres.
- **Position** : REL (référence, biais relatif appris par classe de distance) ; ABS et NOPE comme contrôles.
- **Objectifs** :
  - M0 : réponse plus observation du second élément de chaque segment, poids 0,5 ;
  - M3 : M0 plus objectifs intermédiaires manuels, poids 0,5 ;
  - AUX : supervision privilégiée du résultat de la fonction interne, poids 0,5, tête distincte, jamais utilisée à l'inférence.
- **Régimes** :
  - JOINT : étapes {1, 2, 3, 5} uniformes ;
  - CUM : cumulatif, S1 seul jusqu'à 15 % du budget, puis +S2 jusqu'à 35 %, +S3 jusqu'à 60 %, puis +S5 ; les étapes antérieures restent présentes.
  - Lots de 32, Adam 1e-3 avec échauffement de 100 mises à jour, écrêtage du gradient à 1,0. Données, lots et mises à jour sont identiques entre bras.

| Bras | Position | Objectif | Régime | Rôle |
|---|---|---|---|---|
| **G** | REL | P | JOINT | principal |
| G-CUM | REL | P | CUM | ordre des expériences |
| G-ABS | ABS | P | JOINT | contrôle de position |
| G-NOPE | NOPE | P | JOINT | contrôle de position, secondaire |
| R-AUX | REL | P + AUX | JOINT | référence privilégiée, rapportée à part |
| R-ALT | REL | l'autre objectif (M3 si P = M0, M0 si P = M3) | JOINT | contribution des objectifs intermédiaires |

## 3. Phase A : développement et budgets
- Monde 0, graine 1 : 10 exécutions en mode `dev`, avec arrêt anticipé à la maîtrise stable et un plafond de 24 000 mises à jour.
  - Les 3 positions × 2 objectifs en JOINT.
  - REL × 2 objectifs en CUM.
  - REL × 2 objectifs en JOINT + AUX.
- **Maîtrise** : S1, S2 et S3 chacun ≥ 0,95 sur 200 épisodes, lors de deux évaluations consécutives, à 250 mises à jour d'intervalle.
- **Budget par groupe (objectif, régime, AUX), commun aux positions** :
  - B = 1,5 × la maîtrise stable maximale parmi les exécutions dev du groupe qui maîtrisent, arrondi au 500 supérieur, borné à [2 000, 24 000] ;
  - si aucune exécution du groupe ne maîtrise, B = 24 000 et le groupe est déclaré « limité par l'apprentissage ».
  - Les budgets sont consignés dans `mlcs2/budget.txt` avant la phase B.

## 4. Phase B : confirmation
- 6 bras × mondes {1, 2, 3} × graines {101, 102, 103}, soit 54 exécutions, chacune au budget B fixé de son groupe, **sans sélection**.
- Grille finale à 200 épisodes par mesure : `MlcS2.grid`.

### Critères par exécution
- **G0, porte** : S1 ≥ 0,95. Sinon, l'exécution est non évaluable pour S2 et au-delà.
- **S2 démontré** : S2 ≥ 0,95 ; P1 conjoint ≥ 0,90 ; P5 sur S2 (décalage 16 et 32, 8 intercalaires, 1 distracteur, clé–valeur 2) ≥ 0,90 × S2 de base.
- **S3 démontré** :
  - S3 ≥ 0,95 et S3 − copie de la couleur du mot ≥ 0,45 (seuil de MLC-S maintenu) ;
  - P2 RR conjoint ≥ 0,90 ;
  - **S3 paires retenues ≥ 0,90** (non-mémorisation) ;
  - P5 sur S3 ≥ 0,90 × S3 de base.
- **S4 démontré** : S4 (RT) ≥ 0,90.
- **S5 démontré** : S5 complet ≥ 0,90 et chacun des parenthésages (aléatoire, plat, peigne gauche, peigne droit) ≥ 0,90, **ainsi que** le peigne gauche à profondeur 3 retenu ≥ 0,90.
- **S5x démontré** : ≥ 0,90.
- **Descriptifs** : formats F1, F2 et F3 ; démonstrations inversées ; P2 TR → RT ; np 6–8 sur S2 ; toutes les références.

### Décisions par bras et comparaisons
- **Étape démontrée pour un bras** : au moins 7 exécutions sur 9, avec au moins 2/3 par monde. Si S2 n'est pas démontré, S3 et au-delà sont rapportés de façon descriptive seulement.
- **Comparaisons** (G-CUM − G, G − G-ABS, G − G-NOPE, R-AUX − G, G − R-ALT) : pour chaque étape, écart ≥ 0,10 de la proportion d'exécutions démontrées, **et** au moins 6 couples sur 9 (même monde et même graine) dans le même sens, mesuré par la plus haute étape démontrée. Sinon, « pas de différence démontrée ».
- **Rapport** :
  - toutes les exécutions ;
  - les résultats conditionnels parmi les exécutions qui passent G0 ou maîtrisent S1–S3, qui ne fondent jamais la conclusion principale ;
  - les mises à jour jusqu'à la maîtrise ;
  - la fiabilité (proportion d'exécutions qui maîtrisent) ;
  - les coûts.
- **Arrêts** :
  - moins de 7/9 exécutions passent G0 pour G : G est déclaré non évaluable, et les autres bras sont rapportés de façon descriptive ;
  - aucun nouveau bras ni changement de seuil après observation ; les addenda éventuels sont déclarés.

## 5. Coût estimé
- Essai technique en REL M0 JOINT (`mlcs2/tech_REL_M0_JOINT_w0_s1.log`) : environ 12,5 min pour 250 mises à jour plus une évaluation, **sous forte charge** (charge 14 sur 8 cœurs, MLC-GEN2 en cours). Cela fait environ 3 s par mise à jour en concurrence ; hors concurrence, c'est probablement 2 à 3 fois moins, à mesurer.
  - L'essai a été arrêté à 250 mises à jour pour respecter la limite de 10 min ; la grille n'a pas été exécutée par cet essai.
  - Les séquences sont environ 3 fois plus longues que dans MLC-GEN2.
- **Ordre de grandeur** : une exécution de 24 000 mises à jour représente environ 7 à 20 h selon la charge. La phase A (10 exécutions, plafond de 24 000) et la phase B (54 exécutions) sont donc coûteuses. Si les budgets dev dépassent environ 12 000, il faudra envisager un modèle plus petit ou des lots réduits, dans un addendum déclaré **avant** la phase A.
- Les budgets réels seront connus après la phase A.

## 6. Commandes prêtes (NON LANCÉES)
Elles s'exécutent depuis `experiments/benchmarks/cog-20261202/v20`, avec `CP=/tmp/icl-rel60:/tmp/icl-rel54:<cp54>`.
- Phase A : `mlcs2/jobs_dev.txt` (10 lignes).
- Phase B : `mlcs2/jobs_P1_template.txt`. Les budgets `B_<objectif>_<régime>[_AUX]` et l'objectif `P`/`ALT` y sont à substituer après la phase A et le choix du régime.

Exemple :
```
java -cp $CP fr.rcrn.icl.MlcS2 REL M0 0 JOINT 0 1 24000 dev > mlcs2/dev/dev_REL_M0_JOINT.log
```

## 7. Contrôles techniques
`mlcs2/selftest-mlcs2.txt` : 27/27. Ils couvrent :
- le solveur et l'unicité ;
- l'absence des ensembles retenus à l'entraînement (RT, paires retenues, profondeur 4, peigne gauche à profondeur 3, démonstrations inversées) ;
- la variabilité des règles et des formats ;
- l'absence de démonstration sur un mot interrogé ;
- les références de copie ;
- P1 et P2 ;
- la neutralité des parenthésages ;
- les mondes ;
- les longueurs ;
- l'invariance de REL et NOPE au décalage ;
- la causalité ;
- les paramètres par bras ;
- les gradients ;
- les termes de M3 ;
- la baisse de la perte ;
- le régime CUM.
