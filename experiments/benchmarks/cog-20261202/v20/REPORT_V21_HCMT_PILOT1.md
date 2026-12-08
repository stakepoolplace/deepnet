# RAPPORT V21 — HCMT-01 pilote 1 : composition, hiérarchie contre plat à opérateur TREE apparié — 2026-12-07
- **Statut** : pilote borné, **exploratoire**, préenregistré avant exécution (`PREREGISTRATION_V21_HCMT_PILOT1.md`, empreintes `hcmt/pilot1/freeze.txt`).
- **Exécution conforme** : 36/36 exécutions (mondes 1–3 × graines 1–2 × 6 bras, 4 000 maj., COMP, unités fournies sauf F). Aucun bras, seuil, budget ni règle d'arrêt modifié.
- **Calcul** : local (20 exécutions, ≤ 5 processus, priorité inchangée) et PC de Gabin (16 exécutions, ≤ 4 processus, BelowNormal, autorisé par l'utilisateur).
- **Fichiers** : classes `/tmp/icl-rel72` (local) et `/tmp/icl-rel72r` (copie autonome, distant ; même source, sortie vérifiée identique sur un essai court) ; journaux `hcmt/pilot1/*.log` (distants rapatriés, fins de ligne normalisées ; originaux dans `hcmt/pilot1/remote/`) ; analyse `hcmt/pilot1/analyse.py` → `analyse.txt` ; coûts `hcmt/pilot1/cout.txt`.

## 0. Verdict (contrastes préenregistrés)
| Contraste | Question | VAL | TEST_STRUCT | Verdict |
|---|---|---|---|---|
| K4 = B − A | TREE dans un plat | +0,055 [0,012 ; 0,121] | −0,008 | **non évaluable** (A et B évaluables 0/6) |
| **K1 = D − B** | niveau conceptuel (unités locales + attention entre unités) à TREE et frontières égaux | **+0,528** [0,482 ; 0,571], 6/6 | **+0,776** [0,726 ; 0,823], 6/6 | **soutenu** |
| **K2 = E − D** | objectif de prédiction conceptuelle | −0,019 [−0,051 ; −0,002], 0/6 | −0,035 [−0,122 ; 0,019] | **non soutenu** (VAL : pas de différence détectée au sens du critère, |Δ| ≤ 0,03 ; légèrement défavorable) |
| **K3 = E − C** | hiérarchie + concept contre plat + TREE + prédiction appariée | **+0,482** [0,398 ; 0,551], 6/6 | **+0,741** [0,608 ; 0,831], 6/6 | **soutenu** |
| I = (E − D) − (C − B) | interaction objectif × architecture | −0,047 [−0,093 ; −0,003] | — | rapportée |
| F − E | coût des frontières autonomes (secondaire) | −0,142 [−0,207 ; −0,076] | −0,435 [−0,537 ; −0,338] | rapporté |
- **Arrêt §7** : E évaluable 6/6 → **le succès de P3bis est répliqué** sur trois mondes nouveaux et deux initialisations.
- **Règle « plat + TREE = hiérarchie » non déclenchée** : B (plat + TREE) reste à 0,47 contre 0,98 ; retirer TREE dans B coûte 0,014 (TREE n'y est pas utilisé).

## 1. Contributions distinguées (directive §1)
| Facteur | Constat | Lecture |
|---|---|---|
| **Opérateur TREE** | nécessaire mais non suffisant. Hiérarchie sans TREE (H2+local, échelle) : 0,48 ; plat + TREE (B) : 0,47, TREE inutilisé (−0,014). Dans D/E, retirer TREE coûte 0,27. | TREE n'aide que lorsqu'il reçoit les vecteurs d'unités du niveau conceptuel. |
| **Hiérarchie conceptuelle** (unités locales + attention entre unités + TREE sur ces unités) | K1 soutenu (+0,53 VAL, +0,78 TEST_STRUCT) | C'est la combinaison qui produit la composition. **K1 ne sépare pas la localité des unités de l'attention conceptuelle** : T0 compose des états de jetons non locaux. La séparation est l'objet de REP-LOC (L0 contre L1/L1′/L2/L3), préparée. |
| **Prédiction supplémentaire** (unité suivante, plat) | C − B = +0,03 VAL (non préenregistré comme contraste ; descriptif) | effet négligeable |
| **Prédiction propre au niveau conceptuel** | K2 non soutenu (−0,02/−0,04) ; pas d'aide à la vitesse (maîtrise D 2 500–3 500, E 2 000–3 500, une exécution E non maîtrisée) | l'objectif conceptuel n'apporte rien à la composition dans ce budget ; il double le coût d'un pas (cible EMA) |
| **Découverte autonome des frontières** (N2) | F : TRAIN 0,82, VAL 0,84, TEST_STRUCT 0,47 ; évaluable 2/6 | la composition est partiellement apprise avec des frontières autonomes, mais généralise mal aux structures longues |

**Ce qui n'est pas montré** : une validation de l'hypothèse hiérarchique au sens large. Le résultat porte sur une tâche (composition affine), des **frontières fournies** (privilégiées) pour A–E, un générateur, 6 exécutions par bras. Il établit que, à capacité, calcul et supervision appariés, l'opérateur de composition ne fonctionne que sur des unités conceptuelles locales intégrées, et pas sur des états de jetons contextualisés.

## 2. Non apprenable contre appris sans généralisation
| Bras | TRAIN | VAL | TEST_COMBOS | TEST_STRUCT | NEW_REALIZ | Catégorie |
|---|---|---|---|---|---|---|
| A H0B | 0,45 | 0,41 | 0,26 | 0,17 | 0,16 | **non apprenable** dans le budget (entraînement non maîtrisé) |
| B T0 | 0,46 | 0,47 | 0,26 | 0,16 | 0,17 | non apprenable |
| C T0P | 0,48 | 0,50 | 0,24 | 0,16 | 0,18 | non apprenable |
| D H3+local+nocpt | 1,00 | 1,00 | 0,99 | 0,94 | 0,17 | **appris et généralisé** (combinaisons retenues, structures plus longues) ; pas de transfert aux nouvelles réalisations (non visé) |
| E H3+local | 0,99 | 0,98 | 0,95 | 0,90 | 0,19 | appris et généralisé |
| F H3+local, N2 | 0,82 | 0,84 | 0,64 | 0,47 | 0,18 | **partiellement appris, faible généralisation structurelle** |
NEW_REALIZ (mots nouveaux pour les mêmes fonctions) reste au hasard partout : aucune acquisition en contexte du lexique, ce que l'instrument ne demande pas.

## 3. Par monde et par initialisation (TRAIN / VAL / TEST_COMBOS / TEST_STRUCT)
| Bras | w1 s1 | w2 s1 | w3 s1 | w1 s2 | w2 s2 | w3 s2 |
|---|---|---|---|---|---|---|
| A | 0,45/0,42/0,24/0,19 | 0,38/0,36/0,32/0,19 | 0,46/0,42/0,29/0,15 | 0,46/0,36/0,22/0,16 | 0,49/0,51/0,24/0,17 | 0,47/0,43/0,29/0,16 |
| B | 0,50/0,47/0,29/0,20 | 0,45/0,57/0,24/0,17 | 0,51/0,42/0,24/0,15 | 0,46/0,42/0,27/0,12 | 0,44/0,52/0,30/0,21 | 0,41/0,44/0,23/0,12 |
| C | 0,52/0,45/0,26/0,19 | 0,48/0,61/0,28/0,18 | 0,55/0,51/0,30/0,16 | 0,43/0,41/0,16/0,13 | 0,44/0,56/0,23/0,18 | 0,47/0,46/0,25/0,13 |
| D | 1,00/1,00/1,00/0,99 | 0,98/1,00/0,98/0,85 | 1,00/1,00/0,97/0,94 | 1,00/1,00/1,00/0,99 | 1,00/1,00/1,00/1,00 | 1,00/0,99/0,98/0,85 |
| E | 1,00/1,00/1,00/1,00 | 0,92/0,90/0,72/0,60 | 0,99/0,99/0,98/0,93 | 1,00/1,00/1,00/1,00 | 1,00/1,00/1,00/0,99 | 1,00/0,98/0,98/0,89 |
| F | 0,82/0,86/0,69/0,42 | 0,70/0,66/0,35/0,30 | 0,75/0,75/0,53/0,32 | 0,91/0,94/0,83/0,66 | 0,83/0,86/0,60/0,51 | 0,93/0,96/0,88/0,59 |
- Le monde 2 est le plus difficile pour E (graine 1) et pour F.
- Mises à jour jusqu'à 0,95 VAL : D 3 000/3 500/2 500/3 000/2 500/3 500 ; E 2 500/—/2 500/2 000/3 000/3 500 ; F —/—/—/3 500/—/4 000.

## 4. Mesures conceptuelles (§7) et interventions
- **D et E** :
  - substitution par un synonyme : réponse inchangée 0,99–1,00 ; par une autre fonction : 0,07–0,08 ;
  - cos(E) synonymes 0,96–0,97 contre autres fonctions 0,05–0,10 ;
  - sondes : identité de forme et identité fonctionnelle (synonyme retenu) à 1,00 ;
  - interventions : sans TREE −0,27, neutralisation −0,28, seule la dernière unité −0,28 ;
  - pas d'effondrement (E_sd ≈ 0,90, cos ≈ 0,13).
- **Prédiction conceptuelle (E)** : 0,16, sous la référence bigramme 0,38. Sur ces mondes, l'objectif conceptuel ne prédit pas mieux que la statistique des paires, malgré P2 franchi au monde 0 avec les données ALL.
- **F** :
  - sondes d'identité 0,83–0,90 (forme), 0,53–0,98 (synonyme) ;
  - prédiction conceptuelle 0,25 contre bigramme 0,11 (unités découvertes, référence différente) ;
  - sans TREE −0,21.
- **Plats** : substitution synonyme 0,65–0,73 contre autre fonction 0,37–0,41 (moins de distinction fonctionnelle).

## 5. Coûts (indépendants du nombre de paramètres ; `HcmtCost`, même machine, même lot d'épisodes VAL COMP du monde 1, après le pilote)
| Bras | Paramètres | Inférence (ms/épisode) | Pas d'entraînement, lot 16 (ms) | Coût total jusqu'à 0,95 VAL |
|---|---|---|---|---|
| A H0B | 187 790 | 2,36 | 129 | non atteint |
| B T0 | 187 790 | 2,02 | 117 | non atteint |
| C T0P | 189 918 | 1,97 | 210 | non atteint |
| D H3+local+nocpt | 184 998 | 2,20 | 125 | ≈ 3 000 × 125 ms ≈ 6 min |
| E H3+local | 184 998 | 2,21 | 247 | ≈ 2 500 × 247 ms ≈ 10 min |
| F H3+local N2 | 184 998 | 2,19 | 249 | non atteint (4/6) |
- L'inférence de la hiérarchie (deuxième passe locale de s0) coûte autant que le plat à 4 blocs.
- La cible EMA de l'objectif conceptuel double le coût d'un pas (C et E).
- Les durées murales des journaux mélangent deux machines et des charges différentes ; elles ne sont pas comparées.

## 6. Défaut technique (déclaré)
- **Constat** : dans le bras F (unités découvertes), `HcmtRun.substitution` s'arrête sur une exception d'indice dans les 6 exécutions. L'indice vrai de l'unité substituée n'existe pas toujours parmi les unités découvertes. L'arrêt survient **après** FINAL_PAR_TYPE, SONDES et INTERVENTIONS.
- **Perdu pour F** : SUBSTITUTION, NOUVELLES_COMPOSITIONS, CTX_COHERENCE et TOTAL_SECS. Les mesures principales et les contrastes ne sont pas affectés.
- **Analyse** : le critère « fini » de `analyse.py` est devenu « FINAL_PAR_TYPE présent », et la durée est prise à la dernière évaluation (modification déclarée, sans effet sur les verdicts).
- **Code** : corrigé pour l'avenir (garde d'indice) ; pas de relance (bras secondaire, mesures manquantes non préenregistrées comme critères).
- **NOUVELLES_COMPOSITIONS** : cette mesure mélange COMP, CTX et ASSOC_COMP de TEST_COMBOS. Pour des modèles entraînés sur COMP seul, elle n'est pas interprétable ; TEST_COMBOS/COMP est la mesure retenue.

## 7. Analyses exploratoires (non préenregistrées)
- C − B (+0,03) et l'interaction I (−0,05) sont descriptives.
- La prédiction conceptuelle de E reste sous la référence bigramme : l'objectif conceptuel, tel qu'implémenté, ne capture pas la statistique des unités sur ces mondes avec COMP seul.

## 8. Suites (conformes au §7 du préenregistrement)
- K1 et K3 soutenus → une extension architecturale est permise, **par un nouveau préenregistrement**.
- Priorité (directive du 2026-12-07 soir) : **REP-LOC** (L0, L1, L1′, L2, L3 ; `PROTOCOL_V21_HCMT_REPLOC.md`), pour séparer la localité des unités de l'attention conceptuelle et tester un noyau stable appris.
- Puis l'audit de l'apprentissage conjoint (`PROTOCOL_V21_HCMT_JOINT.md`) et P6-ASSOC (`PROTOCOL_V21_HCMT_P6ASSOC.md`).
- L'objectif conceptuel (K2 non soutenu) n'est pas une condition nécessaire de la composition ici. Il reste à tester là où la prédiction d'unités pourrait servir : segmentation autonome, niveau 2, transfert.

## Note postérieure (2026-12-07, REP-LOC)
`REPORT_V21_HCMT_REPLOC.md` : le masque local n'est pas nécessaire (L1′ = L0) ; TREE échoue sur les états contextualisés C (L1). La lecture de K1 devient : TREE fonctionne sur des **vecteurs d'unités regroupés par segment et projetés**, pas sur des états de jetons ou des états conceptuels contextualisés. Le rôle propre de l'attention conceptuelle reste à isoler (témoin plat + TREE sur moyennes de segment, non lancé).
