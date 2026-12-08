# V21 — MLC-S2 A4 : X3, X3D et X4 à 8 000 mises à jour (2026-12-08, 2 h)
Préenregistrement : `mlcs2/ADDENDUM_A4_X3D_X4_8K.md`.
- Gel : `mlcs2/pilotA4/freeze.txt`. L'analyse `mlcs2/pilotA4/analyse.py` a été figée pendant la campagne, avant toute évaluation postérieure à 4 000 mises à jour → `analyse.txt`.
- **Statut : exploratoire.** Mondes 1–2, graine 1, D9, REL, objectif M0, mode `devfull` (sans arrêt anticipé).
- Calcul : PC de Gabin. 8 exécutions, aucune erreur.
- Contrôles techniques :
  - X3 et X3D sont identiques bit à bit jusqu'à 4 000 (même aide), puis divergent comme prévu ;
  - l'égalité de leur mesure standard à 8 000 dans le monde 1 (0,860 / 0,861) est une coïncidence (172/200 sur les mêmes épisodes ; S9 diffère : 0,825 contre 0,845).

## 1. Phases (exactitude standard **non appariée** ; entre parenthèses : tous les épisodes)
| Cond. | Monde | Pré 3 500–4 000 (aide pleine) | Décroissance 4 250–5 000 | Après 5 250–6 000 | **Ā_fin 7 500–8 000** | Pente 5 000–8 000 (/1 000 maj.) |
|---|---|---|---|---|---|---|
| M0 | 1 | 0,218 | 0,357 | 0,531 | **0,651** (0,672) | +0,052 |
| M0 | 2 | 0,252 | 0,301 | 0,425 | **0,572** (0,565) | +0,075 |
| X3 | 1 | 0,719 | 0,780 | 0,857 | **0,861** (0,865) | −0,001 |
| X3 | 2 | 0,788 | 0,815 | 0,859 | **0,840** (0,843) | −0,006 |
| X3D | 1 | 0,719 | 0,772 | 0,839 | **0,852** (0,862) | +0,005 |
| X3D | 2 | 0,788 | 0,820 | 0,837 | **0,840** (0,840) | −0,001 |
| X4 | 1 | 0,403 | 0,437 | 0,441 | **0,438** (0,448) | −0,008 |
| X4 | 2 | 0,412 | 0,683 | 0,804 | **0,820** (0,825) | +0,012 |

Pour M0, la mesure standard est le champ S9 : même générateur, sans aide (déclaré dans `analyse.py`).

## 2. Critères préenregistrés (§5)
| Critère | Monde 1 | Monde 2 | Verdict |
|---|---|---|---|
| I-X4 : Ā_fin(X4) ≥ 0,90 | 0,438 | 0,820 | **non soutenu** |
| I-X3 : Ā_fin(X3) ≥ 0,90 | 0,861 | 0,840 | **non soutenu** |
| **C-X3D** : Ā_fin ≥ Ā_pré − 0,05 et Ā_pré ≥ 0,50 | 0,852 ≥ 0,669 | 0,840 ≥ 0,738 | **soutenu** |
| A-X3D : Ā_fin(X3D) ≥ 0,90 | 0,852 | 0,840 | **non soutenu** |
| Gain X3 − M0 ≥ +0,20 | +0,210 | +0,268 | **soutenu** |
| Gain X3D − M0 ≥ +0,20 | +0,201 | +0,268 | **soutenu** |
| Gain X4 − M0 ≥ +0,20 | **−0,213** | +0,248 | **partiel (1 monde sur 2)** |

Règles d'interprétation rappelées :
- I-X3, C-X3D et A-X3D reposent sur une annotation **privilégiée**. Aucun n'est un apprentissage autonome.
- Seul I-X4 relève de l'hypothèse développementale. Il n'est pas satisfait.

## 3. Lecture (deux mondes, une graine)
1. **Conservation après retrait de l'aide (C-X3D) : soutenue.**
   - Le circuit formé avec l'aide privilégiée se maintient sans elle pendant 3 000 mises à jour, et progresse même pendant la décroissance : de 0,72–0,79 à 0,84–0,85.
   - X3D finit au niveau de X3 (aide constante) : −0,009 dans le monde 1, 0,000 dans le monde 2.
2. **Il ne progresse plus au-delà, sans supervision privilégiée** (pente après retrait ≈ 0). Mais X3, avec aide constante, plafonne aussi à 0,84–0,86.
   - Le plateau ≈ 0,85 ne dépend donc pas de la présence de l'aide. Il est commun aux conditions aidées, et sa cause n'est pas identifiée.
   - Aucune condition n'atteint la maîtrise (0,90) ni la porte de la note d'identifiabilité (0,95).
3. **X4, objectif construit sur les conséquences observables : résultat divergent selon le monde.**

   | Monde | Ā_fin X4 | Écart à M0 | Dynamique |
   |---|---|---|---|
   | 2 | 0,820 | +0,25 | montée nette à partir de 3 500 (0,41 → 0,82) |
   | 1 | 0,438 | **−0,21** | bloqué dès 3 500 |

   - Dans le monde 1, l'objectif peut donc **nuire** à l'objectif générique.
   - Deux mondes et une graine ne permettent pas de savoir lequel des deux comportements est typique. X4 reste la condition centrale de l'hypothèse ; ce résultat ne la réfute ni ne la soutient.
4. **M0 n'est pas convergé à 8 000** : sa pente vaut encore +0,05 à +0,075 par 1 000 mises à jour, et il décolle vers 4 500–5 000 dans les deux mondes.
   - Les gains sur M0 sont mesurés à budget égal.
   - Ils mesurent surtout une **accélération**. Une asymptote supérieure n'est pas établie.
5. **Sondes** (épisodes S2 ordinaires, pas D9) : transformation@fonction est proche du hasard (≈ 0,10–0,16 ; hasard 0,083), effets@fonction vaut 0,18–0,29 (hasard 0,167). Aucune conclusion, conformément à la directive : une sonde linéaire basse ne prouve pas l'absence d'information.

## 4. Décomposition demandée (§9)
| Aspect | Mesure | État |
|---|---|---|
| identification de la transformation | sonde transformation@fonction | non lisible linéairement (sans conclusion) |
| représentation des conséquences | sonde effets@fonction | faible (sans conclusion) |
| récupération des démonstrations | exactitude appariée, par exemple X3D 0,93 à 8 000 dans le monde 1 | au-dessus du non apparié de 0,05–0,08 |
| application à un argument inédit | exactitude non appariée | 0,84–0,86 (X3, X3D), 0,44–0,82 (X4), 0,57–0,65 (M0) |
| composition | — | **non évaluable** (S3 fermée) |

## 5. Suite
- S3–S5 restent fermées : la porte de 0,95 non appariée n'est pas atteinte.
- Questions ouvertes, sans campagne proposée à ce stade :
  - la cause du plateau ≈ 0,85 ;
  - la divergence de X4 entre mondes, qui demanderait plus de mondes et de graines ;
  - l'asymptote de M0 au-delà de 8 000.
