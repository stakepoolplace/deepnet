# Resume automatique (summarize.py) — seeds: 1,2,3,4,5,6,7,8,9,10

## VAL_ID (succes ; moyenne ± ecart-type [min–max] sur graines)
| bras | succes | contraintes_ok (succes sans rejet) | rejets/ep | passes/ep | succes|interruption | succes|chgt but | succes|sans evenement |
|---|---|---|---|---|---|---|---|
| FULL | 0.698 ± 0.062 [0.60–0.80] | 0.380 ± 0.040 [0.32–0.43] | 1.5 | 24.0 | 0.708 ± 0.070 [0.60–0.80] | 0.603 ± 0.071 [0.48–0.71] | 0.956 ± 0.074 [0.78–1.00] |
| NO_GOAL | 0.497 ± 0.049 [0.38–0.55] | 0.263 ± 0.028 [0.22–0.30] | 1.6 | 23.6 | 0.522 ± 0.062 [0.40–0.60] | 0.265 ± 0.050 [0.19–0.35] | 0.944 ± 0.075 [0.78–1.00] |
| NO_GATE | 0.703 ± 0.053 [0.60–0.80] | 0.348 ± 0.023 [0.30–0.38] | 1.4 | 25.7 | 0.713 ± 0.056 [0.62–0.82] | 0.610 ± 0.042 [0.52–0.68] | 0.944 ± 0.090 [0.78–1.00] |
| GREEDY_LOCAL | 0.833 [0.72,0.91] | 0.833 | 0.00 | 0 (evals) | 0.875 | 0.742 | 1.000 |
| SEARCH_B100 | 0.850 [0.74,0.92] | 0.767 | 0.08 | 59 (evals) | 0.875 | 0.774 | 1.000 |
| SEARCH_B300 | 0.883 [0.78,0.94] | 0.883 | 0.00 | 78 (evals) | 0.925 | 0.806 | 1.000 |
| SEARCH_B1000 | 0.883 [0.78,0.94] | 0.883 | 0.00 | 87 (evals) | 0.925 | 0.806 | 1.000 |
| SEARCH_B5000 | 0.883 [0.78,0.94] | 0.883 | 0.00 | 87 (evals) | 0.925 | 0.806 | 1.000 |

## VAL_CAL (succes ; moyenne ± ecart-type [min–max] sur graines)
| bras | succes | contraintes_ok (succes sans rejet) | rejets/ep | passes/ep | succes|interruption | succes|chgt but | succes|sans evenement |
|---|---|---|---|---|---|---|---|
| FULL | 0.390 ± 0.084 [0.28–0.55] | 0.145 ± 0.043 [0.10–0.23] | 10.1 | 135.9 | 0.341 ± 0.099 [0.15–0.48] | 0.340 ± 0.083 [0.25–0.50] | 0.500 ± 0.137 [0.25–0.75] |
| NO_GOAL | 0.195 ± 0.096 [0.05–0.30] | 0.055 ± 0.027 [0.00–0.10] | 21.4 | 187.6 | 0.133 ± 0.090 [0.00–0.26] | 0.055 ± 0.052 [0.00–0.15] | 0.463 ± 0.177 [0.12–0.62] |
| NO_GATE | 0.388 ± 0.094 [0.25–0.57] | 0.152 ± 0.044 [0.07–0.23] | 5.3 | 108.2 | 0.337 ± 0.097 [0.19–0.48] | 0.370 ± 0.114 [0.20–0.60] | 0.412 ± 0.126 [0.25–0.62] |
| GREEDY_LOCAL | 0.700 [0.55,0.82] | 0.700 | 0.00 | 0 (evals) | 0.667 | 0.750 | 0.750 |
| SEARCH_B100 | 0.600 [0.45,0.74] | 0.575 | 0.07 | 78 (evals) | 0.481 | 0.650 | 0.750 |
| SEARCH_B300 | 0.825 [0.68,0.91] | 0.825 | 0.00 | 209 (evals) | 0.778 | 0.800 | 0.875 |
| SEARCH_B1000 | 0.850 [0.71,0.93] | 0.850 | 0.00 | 491 (evals) | 0.815 | 0.850 | 0.875 |
| SEARCH_B5000 | 0.900 [0.77,0.96] | 0.900 | 0.00 | 1420 (evals) | 0.852 | 0.900 | 1.000 |

## TEST (succes ; moyenne ± ecart-type [min–max] sur graines)
| bras | succes | contraintes_ok (succes sans rejet) | rejets/ep | passes/ep | succes|interruption | succes|chgt but | succes|sans evenement |
|---|---|---|---|---|---|---|---|
| FULL | 0.216 ± 0.059 [0.13–0.34] | 0.021 ± 0.010 [0.00–0.04] | 11.2 | 173.5 | 0.209 ± 0.055 [0.14–0.32] | 0.207 ± 0.065 [0.11–0.32] | 0.163 ± 0.113 [0.00–0.38] |
| NO_GOAL | 0.091 ± 0.041 [0.01–0.15] | 0.018 ± 0.009 [0.00–0.03] | 17.4 | 206.5 | 0.109 ± 0.045 [0.01–0.16] | 0.055 ± 0.036 [0.00–0.12] | 0.025 ± 0.050 [0.00–0.12] |
| NO_GATE | 0.221 ± 0.073 [0.10–0.34] | 0.023 ± 0.019 [0.00–0.05] | 5.9 | 125.3 | 0.215 ± 0.066 [0.11–0.32] | 0.214 ± 0.073 [0.11–0.32] | 0.163 ± 0.168 [0.00–0.50] |
| GREEDY_LOCAL | 0.650 [0.55,0.74] | 0.650 | 0.00 | 0 (evals) | 0.581 | 0.679 | 0.750 |
| SEARCH_B100 | 0.690 [0.59,0.77] | 0.660 | 0.04 | 84 (evals) | 0.622 | 0.625 | 0.875 |
| SEARCH_B300 | 0.800 [0.71,0.87] | 0.790 | 0.01 | 219 (evals) | 0.743 | 0.714 | 1.000 |
| SEARCH_B1000 | 0.890 [0.81,0.94] | 0.890 | 0.00 | 554 (evals) | 0.851 | 0.857 | 1.000 |
| SEARCH_B5000 | 0.940 [0.88,0.97] | 0.940 | 0.00 | 1634 (evals) | 0.919 | 0.929 | 1.000 |

## TEST par graine (succes, ALL / TAILLE / FORME)
- FULL s1: 0.23 / 0.28 / 0.18  (Wilson ALL [0.16,0.32])
- FULL s2: 0.34 / 0.42 / 0.26  (Wilson ALL [0.25,0.44])
- FULL s3: 0.23 / 0.22 / 0.24  (Wilson ALL [0.16,0.32])
- FULL s4: 0.13 / 0.20 / 0.06  (Wilson ALL [0.08,0.21])
- FULL s5: 0.15 / 0.14 / 0.16  (Wilson ALL [0.09,0.23])
- FULL s6: 0.20 / 0.26 / 0.14  (Wilson ALL [0.13,0.29])
- FULL s7: 0.25 / 0.32 / 0.18  (Wilson ALL [0.18,0.34])
- FULL s8: 0.22 / 0.28 / 0.16  (Wilson ALL [0.15,0.31])
- FULL s9: 0.26 / 0.30 / 0.22  (Wilson ALL [0.18,0.35])
- FULL s10: 0.15 / 0.24 / 0.06  (Wilson ALL [0.09,0.23])
- NO_GOAL s1: 0.12 / 0.18 / 0.06  (Wilson ALL [0.07,0.20])
- NO_GOAL s2: 0.15 / 0.20 / 0.10  (Wilson ALL [0.09,0.23])
- NO_GOAL s3: 0.01 / 0.02 / 0.00  (Wilson ALL [0.00,0.05])
- NO_GOAL s4: 0.09 / 0.12 / 0.06  (Wilson ALL [0.05,0.16])
- NO_GOAL s5: 0.07 / 0.08 / 0.06  (Wilson ALL [0.03,0.14])
- NO_GOAL s6: 0.12 / 0.20 / 0.04  (Wilson ALL [0.07,0.20])
- NO_GOAL s7: 0.06 / 0.08 / 0.04  (Wilson ALL [0.03,0.12])
- NO_GOAL s8: 0.05 / 0.10 / 0.00  (Wilson ALL [0.02,0.11])
- NO_GOAL s9: 0.12 / 0.18 / 0.06  (Wilson ALL [0.07,0.20])
- NO_GOAL s10: 0.12 / 0.20 / 0.04  (Wilson ALL [0.07,0.20])
- NO_GATE s1: 0.10 / 0.14 / 0.06  (Wilson ALL [0.06,0.17])
- NO_GATE s2: 0.26 / 0.28 / 0.24  (Wilson ALL [0.18,0.35])
- NO_GATE s3: 0.19 / 0.26 / 0.12  (Wilson ALL [0.13,0.28])
- NO_GATE s4: 0.17 / 0.26 / 0.08  (Wilson ALL [0.11,0.26])
- NO_GATE s5: 0.34 / 0.46 / 0.22  (Wilson ALL [0.25,0.44])
- NO_GATE s6: 0.20 / 0.28 / 0.12  (Wilson ALL [0.13,0.29])
- NO_GATE s7: 0.33 / 0.36 / 0.30  (Wilson ALL [0.25,0.43])
- NO_GATE s8: 0.27 / 0.42 / 0.12  (Wilson ALL [0.19,0.36])
- NO_GATE s9: 0.19 / 0.32 / 0.06  (Wilson ALL [0.13,0.28])
- NO_GATE s10: 0.16 / 0.24 / 0.08  (Wilson ALL [0.10,0.24])

## Criteres (TEST, bras FULL)
- S_FULL = 0.216, S_NO_GOAL = 0.091, S_NO_GATE = 0.221 ; passes moyens FULL = 173 ; evaluations B100/B300 = 84/219
- A1 (S>=0,30) : NON TENUE
- A2 (S>=0,70 et >=80 % graines > 0.65) : NON TENUE
- A3 (S>=0,74 et >=80 % graines > 0.69 ; budget comparable : False) : NON TENUE
- A4 (S>=0,85 et >=80 % graines > 0.80 ; budget comparable : True) : NON TENUE
- A5 (succes sans rejet / succes >= 0,80) : ratio = 0.097 -> NON TENUE
- A6 (succes|interruption 0.209 >= glouton 0.581 - 0,02) : NON TENUE
- A7 (FORME 0.166 >= TAILLE 0.266 - 0,15) : TIENT
- C1 (S_NO_GOAL 0.091 <= S_FULL - 0,15) : NON TENUE
- C2 (S_FULL - S_NO_GATE = -0.005 >= +0,03 et FULL > NO_GATE sur 4/10 graines) : NON TENUE

## B1/B2 contrefactuels (TEST, type ALL ; moyenne sur graines)
- FULL: n_exigeants=612 differe=0.508 acc_but=0.838 acc_but2=0.391 les_deux=0.333 | n_controle=1430 stable=0.813
- NO_GOAL: n_exigeants=612 differe=0.319 acc_but=0.817 acc_but2=0.069 les_deux=0.041 | n_controle=1430 stable=0.755
- NO_GATE: n_exigeants=612 differe=0.534 acc_but=0.850 acc_but2=0.420 les_deux=0.372 | n_controle=1430 stable=0.823
  - DROP FULL: n_ex=267 differe=0.250 les_deux=0.148 stable=0.883
  - DROP NO_GOAL: n_ex=267 differe=0.319 les_deux=0.022 stable=0.710
  - DROP NO_GATE: n_ex=267 differe=0.324 les_deux=0.219 stable=0.868
  - ADD FULL: n_ex=345 differe=0.707 les_deux=0.477 stable=0.799
  - ADD NO_GOAL: n_ex=345 differe=0.319 les_deux=0.057 stable=0.765
  - ADD NO_GATE: n_ex=345 differe=0.697 les_deux=0.491 stable=0.813

## B3 retention / hypotheses / gate (TEST)
- GREEDY_LOCAL: ALREADY_DONE/decision avant=0.0000 apres=0.0000 ; abandons avant=14 apres=8 ; faits_perdus=0 ; hyp VERIFIED=0 REFUTED=0 exactitude=nan ; maj_contexte=0 ; limite_ressources=0.0
- SEARCH_B300: ALREADY_DONE/decision avant=0.0000 apres=0.0000 ; abandons avant=38 apres=16 ; faits_perdus=0 ; hyp VERIFIED=0 REFUTED=0 exactitude=nan ; maj_contexte=0 ; limite_ressources=0.0
- FULL: ALREADY_DONE/decision avant=0.0003 apres=0.0007 ; abandons avant=27116 apres=13384 ; faits_perdus=0 ; hyp VERIFIED=74224 REFUTED=10760 exactitude=0.873 ; maj_contexte=6071 ; limite_ressources=0.0
- NO_GOAL: ALREADY_DONE/decision avant=0.0002 apres=0.0001 ; abandons avant=18405 apres=31863 ; faits_perdus=0 ; hyp VERIFIED=86681 REFUTED=16122 exactitude=0.843 ; maj_contexte=10772 ; limite_ressources=0.0
- NO_GATE: ALREADY_DONE/decision avant=0.0000 apres=0.0009 ; abandons avant=19178 apres=9840 ; faits_perdus=0 ; hyp VERIFIED=52649 REFUTED=5836 exactitude=0.900 ; maj_contexte=0 ; limite_ressources=0.0

## CPU (40 episodes TEST, 1 fil)
- CTRL_FULL_s1: 719.72 ms/episode ; evals/passes 520 ; succes 10/40
- SEARCH_B100: 0.71 ms/episode ; evals/passes 85 ; succes 30/40
- SEARCH_B300: 0.44 ms/episode ; evals/passes 222 ; succes 34/40
- SEARCH_B1000: 1.02 ms/episode ; evals/passes 557 ; succes 37/40
- GREEDY_LOCAL: 0.49 ms/episode ; evals/passes 0 ; succes 28/40
- CTRL_FULL_s6: 433.45 ms/episode ; evals/passes 433 ; succes 7/40
- SEARCH_B100: 0.53 ms/episode ; evals/passes 85 ; succes 30/40
- SEARCH_B300: 0.42 ms/episode ; evals/passes 222 ; succes 34/40
- SEARCH_B1000: 0.80 ms/episode ; evals/passes 557 ; succes 37/40
- GREEDY_LOCAL: 0.45 ms/episode ; evals/passes 0 ; succes 28/40
