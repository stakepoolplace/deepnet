# Resultats du test (graines : 10)

| bras | ACC TRANSFERT | ecart-type | ACC ID | ACC TAILLE | ACC FORME | MSE TRANSFERT | bruit retenu | erreurs vraies retenues | bonnes propres retenues | erreurs observees retenues | precision des erreurs | RN |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| UNIFORM | 0.793 | 0.115 | 0.773 | 0.779 | 0.807 | 0.1044 | 0.286 | 0.095 | 0.619 | 0.354 | 0.265 | 0.96 |
| FIFO | 0.787 | 0.151 | 0.770 | 0.786 | 0.789 | 0.1093 | 0.301 | 0.084 | 0.615 | 0.359 | 0.234 | 1.01 |
| NOVELTY | 0.765 | 0.173 | 0.762 | 0.758 | 0.772 | 0.1018 | 0.293 | 0.088 | 0.620 | 0.361 | 0.236 | 0.98 |
| SURPRISE | 0.731 | 0.176 | 0.719 | 0.721 | 0.741 | 0.4400 | 0.471 | 0.101 | 0.428 | 0.549 | 0.183 | 1.58 |
| ERROR_ONLY | 0.715 | 0.192 | 0.682 | 0.713 | 0.717 | 0.5773 | 0.886 | 0.114 | 0.000 | 1.000 | 0.114 | 2.98 |
| FIXED_EQUAL | 0.691 | 0.099 | 0.683 | 0.656 | 0.727 | 0.3836 | 0.635 | 0.118 | 0.247 | 0.736 | 0.159 | 2.14 |
| SALIENCE_LEARNED | 0.816 | 0.109 | 0.825 | 0.809 | 0.822 | 0.1769 | 0.286 | 0.122 | 0.592 | 0.388 | 0.400 | 0.97 |
| REPLAY_OFF | 0.768 | 0.163 | 0.771 | 0.764 | 0.772 | 0.0984 | 0.298 | 0.108 | 0.594 | 0.379 | 0.379 | 1.00 |
| ABL_surprise | 0.773 | 0.209 | 0.749 | 0.771 | 0.776 | 0.2256 | 0.221 | 0.090 | 0.690 | 0.291 | 0.358 | 0.75 |
| ABL_utilite | 0.815 | 0.149 | 0.820 | 0.808 | 0.821 | 0.1291 | 0.195 | 0.105 | 0.700 | 0.265 | 0.548 | 0.66 |
| ABL_nouveaute | 0.825 | 0.122 | 0.820 | 0.822 | 0.828 | 0.1439 | 0.283 | 0.093 | 0.624 | 0.350 | 0.420 | 0.95 |
| ABL_cout | 0.806 | 0.210 | 0.807 | 0.800 | 0.812 | 0.1716 | 0.233 | 0.113 | 0.654 | 0.316 | 0.396 | 0.79 |
| ORACLE_VAL | 0.925 | 0.026 | 0.922 | 0.927 | 0.922 | 0.1232 | 0.000 | 0.277 | 0.723 | 0.277 | 1.000 | 0.00 |
| ORACLE_TEST | 0.920 | 0.030 | 0.924 | 0.923 | 0.918 | 0.1435 | 0.000 | 0.314 | 0.686 | 0.314 | 1.000 | 0.00 |
| FULL_CLEAN | 0.911 | 0.034 | 0.905 | 0.906 | 0.916 | 0.0425 | 0.298 | 0.095 | 0.607 | 0.138 | 0.689 | 1.00 |

## Criteres pre-enregistres (ACC TRANSFERT, differences appariees par graine ; p exact unilateral)

- C1 LEARNED - UNIFORM (seuil +0,03, p<=0,05) : +0.0230 (ecart-type 0.181 ; 5/10 graines > 0 ; p=0.3535) -> NE TIENT PAS
- C2 LEARNED - FIFO (seuil +0,02, p<=0,05) : +0.0284 (ecart-type 0.220 ; 4/10 graines > 0 ; p=0.3398) -> ne tient pas
- C2 LEARNED - NOVELTY (seuil +0,02, p<=0,05) : +0.0509 (ecart-type 0.238 ; 6/10 graines > 0 ; p=0.2979) -> ne tient pas
- C2 LEARNED - SURPRISE (seuil +0,02, p<=0,05) : +0.0851 (ecart-type 0.226 ; 6/10 graines > 0 ; p=0.1406) -> ne tient pas
  C2 global : NE TIENT PAS
- C3 RN(LEARNED)=0.97 (<=1,25) ; RN(SURPRISE)-RN(LEARNED) = +0.614 (p=0.0215) ; RN(ERROR_ONLY)=2.98 ; RN(UNIFORM)=0.96 -> TIENT
- C4 retrait de surprise : ACC +0.0424 (LEARNED - ablation : +0.0424 (ecart-type 0.218 ; 5/10 graines > 0 ; p=0.2842))
- C4 retrait de utilite : ACC +0.0011 (LEARNED - ablation : +0.0011 (ecart-type 0.218 ; 5/10 graines > 0 ; p=0.4941))
- C4 retrait de nouveaute : ACC -0.0096 (LEARNED - ablation : -0.0096 (ecart-type 0.148 ; 5/10 graines > 0 ; p=0.5801))
- C4 retrait de cout : ACC +0.0096 (LEARNED - ablation : +0.0096 (ecart-type 0.249 ; 4/10 graines > 0 ; p=0.4590))
  C4 (au moins un signal dont le retrait coute >= 0,015, p<=0,05) : NE TIENT PAS (signaux redondants)
- C5 LEARNED - REPLAY_OFF (seuil +0,03) : +0.0474 (ecart-type 0.197 ; 6/10 graines > 0 ; p=0.2471) -> NE TIENT PAS
- C6 LEARNED - FIXED_EQUAL (seuil +0,02) : +0.1245 (ecart-type 0.143 ; 8/10 graines > 0 ; p=0.0156) -> TIENT
- C7 fraction de l'ecart UNIFORM->ORACLE_TEST comblee : 0.18 (UNIFORM 0.793, LEARNED 0.816, ORACLE_VAL 0.925, ORACLE_TEST 0.920, FULL_CLEAN 0.911)

Autres comparaisons (ACC TRANSFERT) : 
- LEARNED - ERROR_ONLY : +0.1011 (ecart-type 0.195 ; 6/10 graines > 0 ; p=0.0723)
- LEARNED - FIXED_EQUAL : +0.1245 (ecart-type 0.143 ; 8/10 graines > 0 ; p=0.0156)
- ID : LEARNED - UNIFORM : +0.0522 (ecart-type 0.192 ; 6/10 graines > 0 ; p=0.2090)

**Verdict pre-enregistre : NON DEMONTRE**
