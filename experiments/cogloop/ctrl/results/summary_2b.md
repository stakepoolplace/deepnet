# Resume automatique (summarize.py) — seeds: 1,2,3,4,5,6,7,8,9,10

## VAL_ID (succes ; moyenne ± ecart-type [min–max] sur graines)
| bras | succes | contraintes_ok (succes sans rejet) | rejets/ep | passes/ep | succes|interruption | succes|chgt but | succes|sans evenement |
|---|---|---|---|---|---|---|---|
| FULL | 0.695 ± 0.044 [0.65–0.77] | 0.363 ± 0.050 [0.28–0.43] | 1.1 | 22.8 | 0.715 ± 0.058 [0.60–0.78] | 0.613 ± 0.054 [0.55–0.71] | 0.933 ± 0.074 [0.78–1.00] |
| NO_GOAL | 0.507 ± 0.068 [0.37–0.62] | 0.290 ± 0.034 [0.23–0.33] | 0.9 | 20.9 | 0.530 ± 0.068 [0.38–0.62] | 0.294 ± 0.091 [0.13–0.42] | 0.900 ± 0.092 [0.78–1.00] |
| NO_GATE | 0.698 ± 0.055 [0.62–0.80] | 0.397 ± 0.031 [0.37–0.45] | 1.4 | 23.8 | 0.720 ± 0.070 [0.62–0.82] | 0.610 ± 0.060 [0.52–0.74] | 0.967 ± 0.071 [0.78–1.00] |
| GREEDY_LOCAL | 0.833 [0.72,0.91] | 0.833 | 0.00 | 0 (evals) | 0.875 | 0.742 | 1.000 |
| SEARCH_B100 | 0.850 [0.74,0.92] | 0.767 | 0.08 | 59 (evals) | 0.875 | 0.774 | 1.000 |
| SEARCH_B300 | 0.883 [0.78,0.94] | 0.883 | 0.00 | 78 (evals) | 0.925 | 0.806 | 1.000 |
| SEARCH_B1000 | 0.883 [0.78,0.94] | 0.883 | 0.00 | 87 (evals) | 0.925 | 0.806 | 1.000 |
| SEARCH_B5000 | 0.883 [0.78,0.94] | 0.883 | 0.00 | 87 (evals) | 0.925 | 0.806 | 1.000 |

## VAL_CAL (succes ; moyenne ± ecart-type [min–max] sur graines)
| bras | succes | contraintes_ok (succes sans rejet) | rejets/ep | passes/ep | succes|interruption | succes|chgt but | succes|sans evenement |
|---|---|---|---|---|---|---|---|
| FULL | 0.517 ± 0.098 [0.30–0.62] | 0.152 ± 0.028 [0.12–0.20] | 4.9 | 85.4 | 0.467 ± 0.095 [0.26–0.59] | 0.460 ± 0.107 [0.25–0.60] | 0.613 ± 0.163 [0.25–0.75] |
| NO_GOAL | 0.278 ± 0.055 [0.20–0.38] | 0.092 ± 0.028 [0.05–0.12] | 11.1 | 88.3 | 0.200 ± 0.058 [0.11–0.30] | 0.055 ± 0.042 [0.00–0.15] | 0.613 ± 0.118 [0.38–0.75] |
| NO_GATE | 0.505 ± 0.055 [0.42–0.60] | 0.165 ± 0.041 [0.07–0.20] | 4.5 | 76.4 | 0.463 ± 0.071 [0.37–0.59] | 0.465 ± 0.078 [0.35–0.60] | 0.562 ± 0.115 [0.38–0.75] |
| GREEDY_LOCAL | 0.700 [0.55,0.82] | 0.700 | 0.00 | 0 (evals) | 0.667 | 0.750 | 0.750 |
| SEARCH_B100 | 0.600 [0.45,0.74] | 0.575 | 0.07 | 78 (evals) | 0.481 | 0.650 | 0.750 |
| SEARCH_B300 | 0.825 [0.68,0.91] | 0.825 | 0.00 | 209 (evals) | 0.778 | 0.800 | 0.875 |
| SEARCH_B1000 | 0.850 [0.71,0.93] | 0.850 | 0.00 | 491 (evals) | 0.815 | 0.850 | 0.875 |
| SEARCH_B5000 | 0.900 [0.77,0.96] | 0.900 | 0.00 | 1420 (evals) | 0.852 | 0.900 | 1.000 |

## TEST (succes ; moyenne ± ecart-type [min–max] sur graines)
| bras | succes | contraintes_ok (succes sans rejet) | rejets/ep | passes/ep | succes|interruption | succes|chgt but | succes|sans evenement |
|---|---|---|---|---|---|---|---|
| FULL | 0.318 ± 0.105 [0.09–0.49] | 0.028 ± 0.017 [0.00–0.06] | 7.8 | 112.6 | 0.301 ± 0.109 [0.07–0.50] | 0.316 ± 0.121 [0.09–0.50] | 0.212 ± 0.159 [0.00–0.50] |
| NO_GOAL | 0.140 ± 0.066 [0.03–0.23] | 0.015 ± 0.010 [0.00–0.04] | 9.6 | 90.1 | 0.154 ± 0.063 [0.04–0.24] | 0.089 ± 0.052 [0.00–0.18] | 0.125 ± 0.148 [0.00–0.50] |
| NO_GATE | 0.291 ± 0.058 [0.19–0.40] | 0.039 ± 0.013 [0.02–0.06] | 10.1 | 111.6 | 0.280 ± 0.055 [0.19–0.39] | 0.295 ± 0.069 [0.16–0.43] | 0.150 ± 0.135 [0.00–0.38] |
| GREEDY_LOCAL | 0.650 [0.55,0.74] | 0.650 | 0.00 | 0 (evals) | 0.581 | 0.679 | 0.750 |
| SEARCH_B100 | 0.690 [0.59,0.77] | 0.660 | 0.04 | 84 (evals) | 0.622 | 0.625 | 0.875 |
| SEARCH_B300 | 0.800 [0.71,0.87] | 0.790 | 0.01 | 219 (evals) | 0.743 | 0.714 | 1.000 |
| SEARCH_B1000 | 0.890 [0.81,0.94] | 0.890 | 0.00 | 554 (evals) | 0.851 | 0.857 | 1.000 |
| SEARCH_B5000 | 0.940 [0.88,0.97] | 0.940 | 0.00 | 1634 (evals) | 0.919 | 0.929 | 1.000 |

## TEST par graine (succes, ALL / TAILLE / FORME)
- FULL s1: 0.29 / 0.40 / 0.18  (Wilson ALL [0.21,0.39])
- FULL s2: 0.40 / 0.42 / 0.38  (Wilson ALL [0.31,0.50])
- FULL s3: 0.25 / 0.38 / 0.12  (Wilson ALL [0.18,0.34])
- FULL s4: 0.09 / 0.16 / 0.02  (Wilson ALL [0.05,0.16])
- FULL s5: 0.27 / 0.34 / 0.20  (Wilson ALL [0.19,0.36])
- FULL s6: 0.33 / 0.42 / 0.24  (Wilson ALL [0.25,0.43])
- FULL s7: 0.38 / 0.50 / 0.26  (Wilson ALL [0.29,0.48])
- FULL s8: 0.27 / 0.38 / 0.16  (Wilson ALL [0.19,0.36])
- FULL s9: 0.41 / 0.46 / 0.36  (Wilson ALL [0.32,0.51])
- FULL s10: 0.49 / 0.54 / 0.44  (Wilson ALL [0.39,0.59])
- NO_GOAL s1: 0.15 / 0.12 / 0.18  (Wilson ALL [0.09,0.23])
- NO_GOAL s2: 0.19 / 0.26 / 0.12  (Wilson ALL [0.13,0.28])
- NO_GOAL s3: 0.17 / 0.24 / 0.10  (Wilson ALL [0.11,0.26])
- NO_GOAL s4: 0.12 / 0.20 / 0.04  (Wilson ALL [0.07,0.20])
- NO_GOAL s5: 0.04 / 0.06 / 0.02  (Wilson ALL [0.02,0.10])
- NO_GOAL s6: 0.14 / 0.18 / 0.10  (Wilson ALL [0.09,0.22])
- NO_GOAL s7: 0.23 / 0.16 / 0.30  (Wilson ALL [0.16,0.32])
- NO_GOAL s8: 0.03 / 0.06 / 0.00  (Wilson ALL [0.01,0.08])
- NO_GOAL s9: 0.10 / 0.18 / 0.02  (Wilson ALL [0.06,0.17])
- NO_GOAL s10: 0.23 / 0.28 / 0.18  (Wilson ALL [0.16,0.32])
- NO_GATE s1: 0.24 / 0.40 / 0.08  (Wilson ALL [0.17,0.33])
- NO_GATE s2: 0.40 / 0.46 / 0.34  (Wilson ALL [0.31,0.50])
- NO_GATE s3: 0.30 / 0.38 / 0.22  (Wilson ALL [0.22,0.40])
- NO_GATE s4: 0.35 / 0.44 / 0.26  (Wilson ALL [0.26,0.45])
- NO_GATE s5: 0.28 / 0.38 / 0.18  (Wilson ALL [0.20,0.37])
- NO_GATE s6: 0.35 / 0.42 / 0.28  (Wilson ALL [0.26,0.45])
- NO_GATE s7: 0.19 / 0.28 / 0.10  (Wilson ALL [0.13,0.28])
- NO_GATE s8: 0.28 / 0.38 / 0.18  (Wilson ALL [0.20,0.37])
- NO_GATE s9: 0.27 / 0.38 / 0.16  (Wilson ALL [0.19,0.36])
- NO_GATE s10: 0.25 / 0.38 / 0.12  (Wilson ALL [0.18,0.34])

## Criteres (TEST, bras FULL)
- S_FULL = 0.318, S_NO_GOAL = 0.140, S_NO_GATE = 0.291 ; passes moyens FULL = 113 ; evaluations B100/B300 = 84/219
- A1 (S>=0,30) : TIENT
- A2 (S>=0,70 et >=80 % graines > 0.65) : NON TENUE
- A3 (S>=0,74 et >=80 % graines > 0.69 ; budget comparable : False) : NON TENUE
- A4 (S>=0,85 et >=80 % graines > 0.80 ; budget comparable : True) : NON TENUE
- A5 (succes sans rejet / succes >= 0,80) : ratio = 0.088 -> NON TENUE
- A6 (succes|interruption 0.301 >= glouton 0.581 - 0,02) : NON TENUE
- A7 (FORME 0.236 >= TAILLE 0.400 - 0,15) : NON TENUE
- C1 (S_NO_GOAL 0.140 <= S_FULL - 0,15) : TIENT
- C2 (S_FULL - S_NO_GATE = +0.027 >= +0,03 et FULL > NO_GATE sur 4/10 graines) : NON TENUE

## B1/B2 contrefactuels (TEST, type ALL ; moyenne sur graines)
- FULL: n_exigeants=612 differe=0.495 acc_but=0.869 acc_but2=0.398 les_deux=0.352 | n_controle=1430 stable=0.853
- NO_GOAL: n_exigeants=612 differe=0.258 acc_but=0.871 acc_but2=0.046 les_deux=0.030 | n_controle=1430 stable=0.827
- NO_GATE: n_exigeants=612 differe=0.510 acc_but=0.881 acc_but2=0.408 les_deux=0.368 | n_controle=1430 stable=0.852
  - DROP FULL: n_ex=267 differe=0.316 les_deux=0.219 stable=0.915
  - DROP NO_GOAL: n_ex=267 differe=0.255 les_deux=0.009 stable=0.794
  - DROP NO_GATE: n_ex=267 differe=0.358 les_deux=0.258 stable=0.896
  - ADD FULL: n_ex=345 differe=0.634 les_deux=0.455 stable=0.840
  - ADD NO_GOAL: n_ex=345 differe=0.261 les_deux=0.046 stable=0.834
  - ADD NO_GATE: n_ex=345 differe=0.629 les_deux=0.452 stable=0.843

## B3 retention / hypotheses / gate (TEST)
- GREEDY_LOCAL: ALREADY_DONE/decision avant=0.0000 apres=0.0000 ; abandons avant=7 apres=4 ; faits_perdus=0 ; hyp VERIFIED=0 REFUTED=0 exactitude=nan ; maj_contexte=0 ; limite_ressources=0.0
- SEARCH_B300: ALREADY_DONE/decision avant=0.0000 apres=0.0000 ; abandons avant=19 apres=8 ; faits_perdus=0 ; hyp VERIFIED=0 REFUTED=0 exactitude=nan ; maj_contexte=0 ; limite_ressources=0.0
- FULL: ALREADY_DONE/decision avant=0.0003 apres=0.0003 ; abandons avant=16291 apres=8007 ; faits_perdus=0 ; hyp VERIFIED=45702 REFUTED=7735 exactitude=0.855 ; maj_contexte=9727 ; limite_ressources=0.0
- NO_GOAL: ALREADY_DONE/decision avant=0.0002 apres=0.0007 ; abandons avant=5719 apres=7987 ; faits_perdus=0 ; hyp VERIFIED=32792 REFUTED=9283 exactitude=0.779 ; maj_contexte=1452 ; limite_ressources=0.0
- NO_GATE: ALREADY_DONE/decision avant=0.0005 apres=0.0124 ; abandons avant=17196 apres=6062 ; faits_perdus=0 ; hyp VERIFIED=43856 REFUTED=9732 exactitude=0.818 ; maj_contexte=0 ; limite_ressources=0.0

## CPU (40 episodes TEST, 1 fil)
- CTRL_FULL_s1: 86.09 ms/episode ; evals/passes 68 ; succes 9/40
- SEARCH_B100: 0.59 ms/episode ; evals/passes 85 ; succes 30/40
- SEARCH_B300: 0.43 ms/episode ; evals/passes 222 ; succes 34/40
- SEARCH_B1000: 0.86 ms/episode ; evals/passes 557 ; succes 37/40
- GREEDY_LOCAL: 0.52 ms/episode ; evals/passes 0 ; succes 28/40
