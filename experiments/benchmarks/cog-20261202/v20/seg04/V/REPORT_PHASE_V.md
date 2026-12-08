# SEG-04 — phase V (validation de l'instrument) : résultat
Préenregistrement `PREREGISTRATION_V21_SEG04.md` (`freeze-seg04.txt`). 10 exécutions (S4, S0, SEQ, W2, S1 × unités (1, 17), (2, 3)), classes `/tmp/icl-rel45`. Synthèse `seg04/V/summary.txt`.

| Critère | Résultat | Verdict |
|---|---|---|
| V1 : S4 résout les tâches | T1 K1–4 ≥ 0,995 ; K8 0,875 / 0,905 ; T3 1,00 / 1,00 ; mots isolés 1,00 ; nouvelles réalisations après expérience K2 0,96 / 0,95 | satisfait |
| V2 : T3(S4) − T3(S0) ≥ 0,30 | +0,65 / +0,675 | satisfait |
| V2 : T3(S4) − T3(SEQ) ≥ 0,30 | SEQ : T3 0,99 / 1,00 → +0,01 / 0,00 | **non satisfait** |
| V3 : couverture de la proposition | rappel des vrais mots 1,00 / 1,00 parmi 60 candidats (aléatoires 0,47 / 0,40) | satisfait |
| V4 : signal de sélection (S1) | AUC de l'utilité T1 + T2 = 1,00 / 1,00 (T1 seul 1,00 / 0,999 ; T2 seul 1,00 / 0,999) | satisfait |

**Verdict : la phase V n'est pas validée (V2/SEQ). P1 n'est pas lancé**, conformément à la règle d'arrêt.

## Cause
Pour SEQ, T3 évalue **tous** les fragments du flux (≈ 108 par épisode), contre ≈ 6 pour S4 : le budget d'évaluation n'était pas apparié. Un encodeur de séquence entière, combiné à une recherche exhaustive, localise le bon fragment. L'avantage des unités intermédiaires n'apparaît donc pas dans la réussite brute de T3. Il apparaît :
- **dans le coût** : candidats évalués ×18 ;
- **dans la composition** : SEQ K3 0,48 / 0,66, K8 0,17 / 0,19, contre S4 0,88 / 0,91 ;
- **dans les nouvelles réalisations** : SEQ 0,13 / 0,35 après expérience, contre S4 0,96 / 0,95 ;
- **dans la substitution** : SEQ 0,55 / 0,69.

C'est une réponse au §6 de la directive : la solution « séquence entière » est aussi utile pour localiser une fonction **si l'on paie la recherche exhaustive**, mais elle ne compose pas.

## Autres observations (descriptives)
- **S0 (lettres)** résout T1 à un mot (0,94–0,96) mais pas au-delà (K2 0,33–0,40). Pour T3 0,33–0,35, le hasard est à 0,19–0,21.
- **S1 (60 candidats statistiques, sans sélection)** est déjà bon : T1 K1–4 ≈ 1,00, K8 0,76–0,78, T3 0,75–0,81, substitution 0,995. Les 15 vrais mots restent actifs, ainsi que 45 autres candidats, dont des paires de mots. Nouvelles réalisations après expérience 0,65 / 0,96.
- **W2 (mots + paires, privilégié)** : K8 0,30–0,34, T3 0,54–0,56, nouvelles réalisations 0,26–0,31. Les regroupements plus grands que le mot **dégradent** la composition profonde et la localisation : 2 unités par 3 mots, mais beaucoup d'unités rares.
- **Identifiabilité des variantes retenues** : un seul effet cohérent pour chaque variante, dans les 10 exécutions.

## Phase V′ (addendum 1 ; T3 à budget apparié B = 8 ; 8 exécutions, `seg04/Vp/`)
| Condition | T3_BUDGET8 (1, 17) / (2, 3) | hasard | candidats évalués sans budget |
|---|---|---|---|
| S4 | 1,000 / 1,000 | 0,33 / 0,31 | 6,0 |
| S1 | 0,810 / 0,745 | 0,29 / 0,26 | 4,8 |
| SEQ | 0,660 / 0,635 | 0,25 / 0,25 | 108 / 122 |
| S0 | 0,250 / 0,235 | 0,19 / 0,21 | 27 / 29 |

- **V2′ : S4 − S0 = +0,75 / +0,765 ; S4 − SEQ = +0,34 / +0,365 → satisfait** dans les 2 unités.
- **Phase V′ validée → P1 lancé** avec les classes `/tmp/icl-rel47`. T3_BUDGET8 est la mesure principale ; T3 sans budget est descriptif.
- Les résultats de V (entraînement déterministe) sont reproduits à l'identique pour les autres mesures.
