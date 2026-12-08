# V20 — Rapport COMP4 (évaluation préenregistrée de l'étape A1 sur D2)

Préenregistrement : `PREREGISTRATION_V20_COMP4.md` (gelé, `freeze-comp4.txt`). 18 exécutions : 6 bras × 3 graines, D2 (S={1,2,5}), 300 000 exemples uniques, lot 32 (9 375 mises à jour), lr 1e-3, aucune sélection de point d'arrêt. C1–C4, cogd, split de test et jeux ARC réservés non touchés. Aucun seuil modifié.

## 1. Résultats par exécution (TRAIN, IID, COMP, CF_IID, CF_COMP, secondes d'entraînement réelles)
| exécution | params | TRAIN | IID | COMP | CF_IID | CF_COMP | s | lecture (préenreg.) |
|---|---|---|---|---|---|---|---|---|
| D2_cn2I4_s1 | 164165 | 0.988 | 0.998 | 0.603 | 0.994 | 0.611 | 2630 | intermédiaire |
| D2_cn2I4_s2 | 164165 | 1.000 | 0.998 | 0.682 | 0.999 | 0.789 | 2871 | intermédiaire |
| D2_cn2I4_s3 | 164165 | 1.000 | 0.984 | 0.474 | 0.954 | 0.456 | 2055 | mémorisation par cellule |
| D2_cn2L4_s1 | 164165 | 1.000 | 0.989 | 0.522 | 0.976 | 0.463 | 2665 | mémorisation par cellule |
| D2_cn2L4_s2 | 164165 | 1.000 | 0.998 | 0.558 | 0.994 | 0.587 | 2885 | mémorisation par cellule |
| D2_cn2L4_s3 | 164165 | 1.000 | 1.000 | 0.499 | 1.000 | 0.483 | 2230 | mémorisation par cellule |
| D2_cn2R4_s1 | 164165 | 0.978 | 0.984 | 0.533 | 0.987 | 0.518 | 2618 | mémorisation par cellule |
| D2_cn2R4_s2 | 164165 | 0.997 | 0.999 | 0.748 | 0.999 | 0.821 | 2857 | intermédiaire |
| D2_cn2R4_s3 | 164165 | 0.989 | 0.986 | 0.531 | 0.976 | 0.577 | 2041 | mémorisation par cellule |
| D2_cn3L4_s1 | 143045 | 1.000 | 1.000 | 0.403 | 1.000 | 0.374 | 2246 | mémorisation par cellule |
| D2_cn3L4_s2 | 143045 | 0.990 | 0.970 | 0.645 | 0.936 | 0.656 | 2467 | intermédiaire |
| D2_cn3L4_s3 | 143045 | 0.989 | 0.997 | 0.509 | 0.992 | 0.483 | 1633 | mémorisation par cellule |
| D2_flat4_s1 | 152133 | 1.000 | 0.995 | 0.616 | 0.996 | 0.710 | 3118 | intermédiaire |
| D2_flat4_s2 | 152133 | 1.000 | 1.000 | 0.592 | 1.000 | 0.542 | 3296 | mémorisation par cellule |
| D2_flat4_s3 | 152133 | 1.000 | 1.000 | 0.563 | 1.000 | 0.557 | 2195 | mémorisation par cellule |
| D2_flat_s1 | 118917 | 1.000 | 0.999 | 0.548 | 0.998 | 0.549 | 2314 | mémorisation par cellule |
| D2_flat_s2 | 118917 | 1.000 | 1.000 | 0.628 | 1.000 | 0.702 | 2548 | intermédiaire |
| D2_flat_s3 | 118917 | 1.000 | 0.998 | 0.557 | 0.997 | 0.496 | 2217 | mémorisation par cellule |

## 2. Moyennes par bras (3 graines ; descriptif)
| bras | TRAIN | IID | COMP | CF_IID | CF_COMP | COMP min–max |
|---|---|---|---|---|---|---|
| flat | 1.000 | 0.999 | 0.578 | 0.998 | 0.582 | 0.55–0.63 |
| flat4 | 1.000 | 0.998 | 0.590 | 0.999 | 0.603 | 0.56–0.62 |
| cn2L4 | 1.000 | 0.996 | 0.526 | 0.990 | 0.511 | 0.50–0.56 |
| cn2R4 | 0.988 | 0.990 | 0.604 | 0.987 | 0.639 | 0.53–0.75 |
| cn2I4 | 0.996 | 0.993 | 0.586 | 0.982 | 0.619 | 0.47–0.68 |
| cn3L4 | 0.993 | 0.989 | 0.519 | 0.976 | 0.504 | 0.40–0.65 |

## 3. Exactitude par cellule tenue à l'écart (COMP, par graine)
| exécution | LT0_SWP | LT1_NEG | LT2_NEG | SUC0_SWP | SUC1_SWP | SUC2_NEG |
|---|---|---|---|---|---|---|
| D2_cn2I4_s1 | 0.47 | 0.82 | 0.39 | 0.56 | 0.83 | 0.55 |
| D2_cn2I4_s2 | 0.85 | 0.99 | 0.72 | 0.64 | 0.63 | 0.26 |
| D2_cn2I4_s3 | 0.25 | 0.89 | 0.37 | 0.54 | 0.64 | 0.16 |
| D2_cn2L4_s1 | 0.25 | 0.60 | 0.80 | 0.42 | 0.70 | 0.37 |
| D2_cn2L4_s2 | 0.53 | 0.84 | 0.50 | 0.51 | 0.86 | 0.11 |
| D2_cn2L4_s3 | 0.51 | 0.45 | 0.57 | 0.53 | 0.67 | 0.26 |
| D2_cn2R4_s1 | 0.50 | 0.75 | 0.40 | 0.52 | 0.64 | 0.39 |
| D2_cn2R4_s2 | 0.68 | 1.00 | 0.91 | 0.47 | 0.68 | 0.74 |
| D2_cn2R4_s3 | 0.73 | 0.61 | 0.34 | 0.56 | 0.82 | 0.12 |
| D2_cn3L4_s1 | 0.30 | 0.61 | 0.00 | 0.51 | 0.56 | 0.44 |
| D2_cn3L4_s2 | 0.53 | 0.93 | 0.71 | 0.55 | 0.74 | 0.40 |
| D2_cn3L4_s3 | 0.14 | 0.97 | 0.73 | 0.51 | 0.59 | 0.10 |
| D2_flat4_s1 | 0.84 | 0.65 | 0.67 | 0.53 | 0.76 | 0.24 |
| D2_flat4_s2 | 0.60 | 0.93 | 0.44 | 0.59 | 0.72 | 0.27 |
| D2_flat4_s3 | 0.65 | 0.51 | 0.64 | 0.61 | 0.53 | 0.44 |
| D2_flat_s1 | 0.58 | 0.54 | 0.51 | 0.48 | 0.66 | 0.51 |
| D2_flat_s2 | 0.54 | 0.97 | 0.71 | 0.48 | 0.77 | 0.30 |
| D2_flat_s3 | 0.49 | 0.73 | 0.55 | 0.52 | 0.51 | 0.54 |

## 4. Transplantation de l'opération (suit le donneur / contrôle ID conserve)
- D2_cn2I4_s1 : transplantOp(suit donneur / contrôle ID conserve) U0:0.04/0.94 U1:0.53/0.52 U2:0.00/1.00 U3:0.00/1.00 
- D2_cn2I4_s2 : transplantOp(suit donneur / contrôle ID conserve) U0:0.26/0.67 U1:0.69/0.55 U2:0.11/0.89 U3:0.03/1.00 
- D2_cn2I4_s3 : transplantOp(suit donneur / contrôle ID conserve) U0:0.40/0.56 U1:0.15/0.98 U2:0.10/0.91 U3:0.01/0.99 
- D2_cn2L4_s1 : transplantOp(suit donneur / contrôle ID conserve) U0:0.17/0.87 U1:0.16/0.82 U2:0.13/0.87 U3:0.10/0.91 
- D2_cn2L4_s2 : transplantOp(suit donneur / contrôle ID conserve) U0:0.23/0.76 U1:0.19/0.84 U2:0.20/0.75 U3:0.07/0.89 
- D2_cn2L4_s3 : transplantOp(suit donneur / contrôle ID conserve) U0:0.24/0.69 U1:0.25/0.69 U2:0.25/0.69 U3:0.25/0.72 
- D2_cn2R4_s1 : transplantOp(suit donneur / contrôle ID conserve) U0:0.17/0.84 U1:0.10/0.81 U2:0.06/0.92 U3:0.46/0.71 
- D2_cn2R4_s2 : transplantOp(suit donneur / contrôle ID conserve) U0:0.00/1.00 U1:0.00/1.00 U2:0.30/0.67 U3:0.06/0.86 
- D2_cn2R4_s3 : transplantOp(suit donneur / contrôle ID conserve) U0:0.32/0.75 U1:0.12/0.86 U2:0.05/0.94 U3:0.20/0.68 
- D2_cn3L4_s1 : transplantation non implémentée pour cette architecture
- D2_cn3L4_s2 : transplantation non implémentée pour cette architecture
- D2_cn3L4_s3 : transplantation non implémentée pour cette architecture
- D2_flat4_s1 : transplantOp(suit donneur / contrôle ID conserve) L0:0.72/0.99 L1:0.03/0.99 L2:0.01/0.99 L3:0.01/0.99 L4:0.01/0.99 
- D2_flat4_s2 : transplantOp(suit donneur / contrôle ID conserve) L0:0.62/1.00 L1:0.07/0.99 L2:0.04/1.00 L3:0.00/1.00 L4:0.00/1.00 
- D2_flat4_s3 : transplantOp(suit donneur / contrôle ID conserve) L0:0.65/1.00 L1:0.06/0.85 L2:0.01/0.99 L3:0.00/0.99 L4:0.00/1.00 
- D2_flat_s1 : transplantOp(suit donneur / contrôle ID conserve) L0:0.60/1.00 L1:0.14/0.94 L2:0.00/1.00 L3:0.00/1.00 
- D2_flat_s2 : transplantOp(suit donneur / contrôle ID conserve) L0:0.71/1.00 L1:0.01/1.00 L2:0.00/1.00 L3:0.00/1.00 
- D2_flat_s3 : transplantOp(suit donneur / contrôle ID conserve) L0:0.63/0.99 L1:0.01/0.99 L2:0.00/1.00 L3:0.01/0.99 

Critère préenregistré (site avec suivi du donneur ≥ 0,70 **et** contrôle ≥ 0,90) : seul `flat4_s1` à la couche 0 (0,72 / 0,99) le franchit ; plat 3 couches : 0,60–0,71 à la couche 0 (non atteint) ; couches plus profondes et toutes les unités des `cn2*` : suivi ≈ 0 à 0,5 (non satisfait). `cn3L4` : transplantation non implémentée → **« non évaluée »** (pas un échec).

## 5. Évaluabilité, contrastes, verdict
- **Évaluabilité** : les 18 exécutions satisfont TRAIN ≥ 0,97, IID ≥ 0,95, CF_IID ≥ 0,90, TRAIN − IID ≤ 0,03 ; les 6 bras sont évaluables (3/3 graines). L'échec de composition n'est donc **pas** un artefact de non-évaluabilité (contrairement à COMP/COMP2 sous l'ancien réglage).
- **Composition** : aucune exécution n'atteint COMP ≥ 0,90 (maximum 0,748, `cn2R4_s2`). 12/18 exécutions sont en « mémorisation par cellule » (COMP ∈ [0,40 ; 0,60]), 6/18 intermédiaires (0,60–0,75), 0 « relation seule ». **Composition faible : 0/6 bras.** Le plat 3 ou 4 couches, CNet v2 (appris/aléatoire/imposé) et CNet v3 apprennent l'instrument et le généralisent en IID/contrefactuel (≈ 0,99) sans composer les cellules tenues à l'écart (LT/SUC × NEG/SWP).
- **Contrastes préenregistrés** (min des graines du bras haut − max du bras bas ≥ 0,05, COMP et CF_COMP) : aucun n'est satisfait (cn2L4 vs cn2R4, cn2L4 vs flat/flat4, cn2I4 vs cn2L4, flat4 vs flat, cn3L4 vs cn2L4). Les écarts de moyenne (0,52–0,60) sont inférieurs à la dispersion inter-graines (jusqu'à 0,27 pour cn2R4). Aucun effet du regroupement appris, de la profondeur, de la structure imposée ni du regroupement itératif n'est démontré.
- **Transplantation** : critère franchi par un seul site (flat4_s1, couche 0). `cn3L4` non évaluée (non implémentée). Le suivi du donneur à la couche 0 du plat (0,60–0,72) indique que l'opération est lue tôt, mais la recomposition aux couches suivantes ne suit pas le donneur → pas d'unité ni de couche à identité fonctionnelle réutilisable établie.
- **Concepts** : les unités des `cn2*` ne sont pas des concepts au sens du protocole (aucune identité fonctionnelle ni composition). cn2R4 (regroupement aléatoire) ≈ cn2L4 ≈ plat : le bénéfice d'apprentissage observé en D1 (compression latente) ne se traduit ni par un avantage de regroupement appris ni par une réutilisation fonctionnelle.
- **Coûts réels** : entraînement 1 633–3 296 s par exécution sous charge variable (6 processus concurrents sur 8 cœurs ; les durées ne sont pas comparables entre bras de façon stricte). Mises à jour : 9 375 (300 000/32) ; paramètres : 118 917 (flat), 152 133 (flat4), 164 165 (cn2*), 143 045 (cn3L4). Coût d'inférence non mesuré séparément (non préenregistré) ; mentionné comme manquant.
- **Verdict** : **composition non démontrée sur D2 pour tous les bras évaluables** ; ce résultat est une **non-composition mesurée** (instrument appris, partition tenue à l'écart non composée), pas une non-évaluabilité. Il est obtenu à une graine-partition de développement D2 (3 graines) ; il ne justifie pas l'ouverture de C1–C4. Limites : un seul réglage d'optimisation et budget (300k) ; l'absence de composition peut dépendre du budget/du réglage (non testé, aucun nouveau bras sans nouveau préenregistrement).
- Hypothèses distinguées : (i) compression latente — plausible en D1 (apprentissage) mais sans effet sur COMP ; (ii) regroupement appris — non démontré (cn2L4 ≤ cn2R4) ; (iii) réutilisation fonctionnelle — non démontrée (transplantation non satisfaite).
- Contrôles supplémentaires : aucun exécuté (toute extension = exploratoire et nécessiterait un nouveau préenregistrement). Aucune relecture opportuniste des partitions réservées.
