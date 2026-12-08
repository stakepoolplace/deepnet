## 1. Résultats par exécution
| exéc. | params | TRAIN | IID | COMP | CF_IID | CF_COMP | ex. maîtrise | s | µs inf. | évaluable | maîtrise indiv. | lecture |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M0_s1 | 118917 | 0.967 | 0.991 | 0.564 | 0.989 | 0.488 | 100000 | 1583 | 2318 | False | False | non évaluable |
| M0_s2 | 118917 | 0.987 | 0.996 | 0.550 | 0.998 | 0.509 | 100000 | 1440 | 2170 | True | True | mémorisation par cellule |
| M0_s3 | 118917 | 1.000 | 0.998 | 0.583 | 0.999 | 0.638 | 100000 | 1308 | 2086 | True | True | mémorisation par cellule |
| M1_s1 | 164165 | 0.996 | 0.988 | 0.545 | 0.970 | 0.467 | 150016 | 1651 | 1991 | True | True | mémorisation par cellule |
| M1_s2 | 164165 | 0.996 | 0.994 | 0.619 | 0.996 | 0.648 | 100000 | 1620 | 2023 | True | True | intermédiaire |
| M1_s3 | 164165 | 0.998 | 0.997 | 0.519 | 0.994 | 0.477 | 100000 | 1135 | 1047 | True | True | mémorisation par cellule |
| M2_s1 | 226693 | 0.973 | 0.979 | 0.518 | 0.971 | 0.593 | 100000 | 2057 | 2463 | True | True | mémorisation par cellule |
| M2_s2 | 226693 | 1.000 | 0.992 | 0.683 | 0.982 | 0.700 | 100000 | 1908 | 2265 | True | True | intermédiaire |
| M2_s3 | 226693 | 1.000 | 0.998 | 0.559 | 0.996 | 0.502 | 150016 | 1861 | 2267 | True | True | mémorisation par cellule |
| M3_s1 | 265477 | 0.990 | 0.995 | 0.592 | 0.992 | 0.617 | 100000 | 2531 | 3193 | True | True | mémorisation par cellule |
| M3_s2 | 265477 | 0.999 | 0.990 | 0.590 | 0.990 | 0.676 | 50016 | 2414 | 3503 | True | True | mémorisation par cellule |
| M3_s3 | 265477 | 0.963 | 0.990 | 0.547 | 0.992 | 0.497 | 100000 | 2345 | 2918 | False | False | non évaluable |
| M4_s1 | 265477 | 0.551 | 0.561 | 0.444 | 0.000 | 0.002 | -1 | 1903 | 2351 | False | False | non évaluable |
| M4_s2 | 265477 | 0.540 | 0.571 | 0.424 | 0.000 | 0.001 | -1 | 1739 | 2345 | False | False | non évaluable |
| M4_s3 | 265477 | 0.553 | 0.564 | 0.439 | 0.000 | 0.000 | -1 | 1694 | 2038 | False | False | non évaluable |
| M6_s1 | 248837 | 0.999 | 0.997 | 0.549 | 0.996 | 0.654 | 100000 | 2613 | 3258 | True | True | mémorisation par cellule |
| M6_s2 | 248837 | 1.000 | 0.999 | 0.795 | 0.996 | 0.898 | 50016 | 2474 | 3126 | True | True | intermédiaire |
| M6_s3 | 248837 | 1.000 | 0.997 | 0.573 | 0.996 | 0.521 | 100000 | 2315 | 2973 | True | True | mémorisation par cellule |

## 2. Moyennes par bras (min–max COMP) et verdicts préenregistrés
| bras | n graines | évaluable (≥2/3) | COMP moy [min–max] | CF_COMP moy [min–max] | IID moy | ex. maîtrise (médiane) | factorisation vérifiée (≥2/3) | lectures |
|---|---|---|---|---|---|---|---|---|
| M0 | 3 | 2/3 | 0.566 [0.55–0.58] | 0.545 [0.49–0.64] | 0.995 | 100000 | n/a | non évaluable, mémorisation par cellule, mémorisation par cellule |
| M1 | 3 | 3/3 | 0.561 [0.52–0.62] | 0.531 [0.47–0.65] | 0.993 | 100000 | n/a | mémorisation par cellule, intermédiaire, mémorisation par cellule |
| M2 | 3 | 3/3 | 0.587 [0.52–0.68] | 0.598 [0.50–0.70] | 0.990 | 100000 | 0/3 | mémorisation par cellule, intermédiaire, mémorisation par cellule |
| M3 | 3 | 2/3 | 0.576 [0.55–0.59] | 0.597 [0.50–0.68] | 0.992 | 100000 | 0/3 | mémorisation par cellule, mémorisation par cellule, non évaluable |
| M4 | 3 | 0/3 | 0.436 [0.42–0.44] | 0.001 [0.00–0.00] | 0.565 | n/a | 0/3 | non évaluable, non évaluable, non évaluable |
| M6 | 3 | 3/3 | 0.639 [0.55–0.80] | 0.691 [0.52–0.90] | 0.998 | 100000 | 0/3 | mémorisation par cellule, intermédiaire, mémorisation par cellule |

## 3. Contrastes (min graines bras haut − max graines bras bas ≥ 0,05 sur COMP et CF_COMP)
- M2 vs M0/M1/M6 : M0: ΔCOMP=-0.065, ΔCF_COMP=-0.136; M1: ΔCOMP=-0.101, ΔCF_COMP=-0.146; M6: ΔCOMP=-0.277, ΔCF_COMP=-0.396 → signal=False
- M3 vs M0/M1/M6 : M0: ΔCOMP=-0.036, ΔCF_COMP=-0.141; M1: ΔCOMP=-0.072, ΔCF_COMP=-0.151; M6: ΔCOMP=-0.248, ΔCF_COMP=-0.401 → signal=False
- M4 vs M0/M1/M6 : M0: ΔCOMP=-0.159, ΔCF_COMP=-0.638; M1: ΔCOMP=-0.195, ΔCF_COMP=-0.648; M6: ΔCOMP=-0.371, ΔCF_COMP=-0.898 → signal=False
- M6 vs M0/M1 : M0: ΔCOMP=-0.034, ΔCF_COMP=-0.117; M1: ΔCOMP=-0.070, ΔCF_COMP=-0.127 → signal=False
- modularité (M6 vs M0) : ΔCOMP(min−max)=-0.034 ; ΔCOMP(moyennes)=+0.073
- modularité (M6 vs M1) : ΔCOMP(min−max)=-0.070 ; ΔCOMP(moyennes)=+0.078
- spécialisation / conditionnement (M3 vs M6) : ΔCOMP(min−max)=-0.248 ; ΔCOMP(moyennes)=-0.063
- séparation des paramètres (M3 vs M2) : ΔCOMP(min−max)=-0.136 ; ΔCOMP(moyennes)=-0.010
- information privilégiée (M4 vs M3) : ΔCOMP(min−max)=-0.168 ; ΔCOMP(moyennes)=-0.141

## 4. Cellules tenues à part (COMP) par exécution
- M0_s1 : LT0_NEG=0.65 LT1_NEG=0.65 LT2_SWP=0.47 SUC0_NEG=0.36 SUC1_SWP=0.79 SUC2_SWP=0.47
- M0_s2 : LT0_NEG=0.53 LT1_NEG=0.54 LT2_SWP=0.55 SUC0_NEG=0.37 SUC1_SWP=0.80 SUC2_SWP=0.50
- M0_s3 : LT0_NEG=0.57 LT1_NEG=0.68 LT2_SWP=0.50 SUC0_NEG=0.50 SUC1_SWP=0.71 SUC2_SWP=0.54
- M1_s1 : LT0_NEG=0.54 LT1_NEG=0.71 LT2_SWP=0.49 SUC0_NEG=0.40 SUC1_SWP=0.71 SUC2_SWP=0.41
- M1_s2 : LT0_NEG=0.51 LT1_NEG=0.80 LT2_SWP=0.70 SUC0_NEG=0.39 SUC1_SWP=0.80 SUC2_SWP=0.52
- M1_s3 : LT0_NEG=0.47 LT1_NEG=0.56 LT2_SWP=0.33 SUC0_NEG=0.55 SUC1_SWP=0.75 SUC2_SWP=0.47
- M2_s1 : LT0_NEG=0.50 LT1_NEG=0.55 LT2_SWP=0.50 SUC0_NEG=0.43 SUC1_SWP=0.69 SUC2_SWP=0.44
- M2_s2 : LT0_NEG=0.97 LT1_NEG=0.63 LT2_SWP=0.86 SUC0_NEG=0.48 SUC1_SWP=0.64 SUC2_SWP=0.51
- M2_s3 : LT0_NEG=0.69 LT1_NEG=0.57 LT2_SWP=0.47 SUC0_NEG=0.50 SUC1_SWP=0.61 SUC2_SWP=0.51
- M3_s1 : LT0_NEG=0.45 LT1_NEG=0.97 LT2_SWP=0.52 SUC0_NEG=0.42 SUC1_SWP=0.71 SUC2_SWP=0.49
- M3_s2 : LT0_NEG=0.59 LT1_NEG=0.64 LT2_SWP=0.78 SUC0_NEG=0.37 SUC1_SWP=0.55 SUC2_SWP=0.61
- M3_s3 : LT0_NEG=0.52 LT1_NEG=0.58 LT2_SWP=0.45 SUC0_NEG=0.54 SUC1_SWP=0.71 SUC2_SWP=0.49
- M4_s1 : LT0_NEG=0.44 LT1_NEG=0.49 LT2_SWP=0.54 SUC0_NEG=0.10 SUC1_SWP=0.52 SUC2_SWP=0.57
- M4_s2 : LT0_NEG=0.48 LT1_NEG=0.52 LT2_SWP=0.49 SUC0_NEG=0.11 SUC1_SWP=0.50 SUC2_SWP=0.45
- M4_s3 : LT0_NEG=0.47 LT1_NEG=0.49 LT2_SWP=0.50 SUC0_NEG=0.12 SUC1_SWP=0.51 SUC2_SWP=0.55
- M6_s1 : LT0_NEG=0.54 LT1_NEG=0.65 LT2_SWP=0.50 SUC0_NEG=0.45 SUC1_SWP=0.69 SUC2_SWP=0.47
- M6_s2 : LT0_NEG=0.95 LT1_NEG=0.98 LT2_SWP=0.88 SUC0_NEG=0.57 SUC1_SWP=0.81 SUC2_SWP=0.59
- M6_s3 : LT0_NEG=0.47 LT1_NEG=0.76 LT2_SWP=0.51 SUC0_NEG=0.40 SUC1_SWP=0.75 SUC2_SWP=0.54

## 5. Interventions (modèles à interface) : tout / strict (copieDonneur, inertie)
- M2_s1 : OP_vue: tout=0.123 strict=0.047 (copie 0.95, inertie 0.95) | OP_tenue: tout=0.337 strict=0.033 (copie 0.97, inertie 0.97) | REL_vue: tout=0.103 strict=0.027 (copie 0.97, inertie 0.97) | REL_tenue: tout=0.377 strict=0.030 (copie 0.97, inertie 0.97) | OPID_seen: tout=0.067 strict=0.000 (copie 1.00, inertie 1.00)
- M2_s2 : OP_vue: tout=0.087 strict=0.003 (copie 1.00, inertie 1.00) | OP_tenue: tout=0.313 strict=0.010 (copie 0.99, inertie 0.99) | REL_vue: tout=0.047 strict=0.007 (copie 0.99, inertie 0.99) | REL_tenue: tout=0.357 strict=0.010 (copie 0.99, inertie 0.99) | OPID_seen: tout=0.067 strict=0.000 (copie 1.00, inertie 1.00)
- M2_s3 : OP_vue: tout=0.093 strict=0.010 (copie 0.99, inertie 0.99) | OP_tenue: tout=0.307 strict=0.000 (copie 1.00, inertie 1.00) | REL_vue: tout=0.050 strict=0.007 (copie 0.99, inertie 0.99) | REL_tenue: tout=0.360 strict=0.000 (copie 1.00, inertie 1.00) | OPID_seen: tout=0.067 strict=0.000 (copie 1.00, inertie 1.00)
- M3_s1 : OP_vue: tout=0.090 strict=0.000 (copie 1.00, inertie 1.00) | OP_tenue: tout=0.313 strict=0.003 (copie 1.00, inertie 1.00) | REL_vue: tout=0.047 strict=0.000 (copie 1.00, inertie 1.00) | REL_tenue: tout=0.360 strict=0.007 (copie 0.99, inertie 0.99) | OPID_seen: tout=0.070 strict=0.007 (copie 0.99, inertie 0.99)
- M3_s2 : OP_vue: tout=0.100 strict=0.020 (copie 0.98, inertie 0.98) | OP_tenue: tout=0.310 strict=0.017 (copie 0.98, inertie 0.98) | REL_vue: tout=0.060 strict=0.030 (copie 0.97, inertie 0.97) | REL_tenue: tout=0.363 strict=0.013 (copie 0.99, inertie 0.99) | OPID_seen: tout=0.067 strict=0.000 (copie 1.00, inertie 1.00)
- M3_s3 : OP_vue: tout=0.183 strict=0.083 (copie 0.92, inertie 0.92) | OP_tenue: tout=0.303 strict=0.030 (copie 0.97, inertie 0.97) | REL_vue: tout=0.137 strict=0.060 (copie 0.94, inertie 0.94) | REL_tenue: tout=0.337 strict=0.030 (copie 0.97, inertie 0.97) | OPID_seen: tout=0.177 strict=0.137 (copie 0.86, inertie 0.86)
- M4_s1 : OP_vue: tout=0.500 strict=0.510 (copie 0.49, inertie 0.49) | OP_tenue: tout=0.560 strict=0.470 (copie 0.53, inertie 0.53) | REL_vue: tout=0.507 strict=0.490 (copie 0.51, inertie 0.51) | REL_tenue: tout=0.540 strict=0.467 (copie 0.53, inertie 0.53) | OPID_seen: tout=0.530 strict=0.477 (copie 0.52, inertie 0.52)
- M4_s2 : OP_vue: tout=0.500 strict=0.423 (copie 0.58, inertie 0.58) | OP_tenue: tout=0.280 strict=0.297 (copie 0.70, inertie 0.70) | REL_vue: tout=0.460 strict=0.387 (copie 0.61, inertie 0.61) | REL_tenue: tout=0.333 strict=0.250 (copie 0.75, inertie 0.75) | OPID_seen: tout=0.437 strict=0.480 (copie 0.52, inertie 0.52)
- M4_s3 : OP_vue: tout=0.503 strict=0.467 (copie 0.53, inertie 0.53) | OP_tenue: tout=0.613 strict=0.530 (copie 0.47, inertie 0.47) | REL_vue: tout=0.503 strict=0.500 (copie 0.50, inertie 0.50) | REL_tenue: tout=0.557 strict=0.540 (copie 0.46, inertie 0.46) | OPID_seen: tout=0.520 strict=0.487 (copie 0.51, inertie 0.51)
- M6_s1 : OP_vue: tout=0.307 strict=0.177 (copie 0.82, inertie 0.82) | OP_tenue: tout=0.463 strict=0.240 (copie 0.76, inertie 0.76) | REL_vue: tout=0.247 strict=0.210 (copie 0.79, inertie 0.79) | REL_tenue: tout=0.507 strict=0.203 (copie 0.80, inertie 0.80) | OPID_seen: tout=0.170 strict=0.050 (copie 0.95, inertie 0.95)
- M6_s2 : OP_vue: tout=0.097 strict=0.000 (copie 1.00, inertie 1.00) | OP_tenue: tout=0.313 strict=0.007 (copie 0.99, inertie 0.99) | REL_vue: tout=0.050 strict=0.000 (copie 1.00, inertie 1.00) | REL_tenue: tout=0.360 strict=0.003 (copie 1.00, inertie 1.00) | OPID_seen: tout=0.067 strict=0.000 (copie 1.00, inertie 1.00)
- M6_s3 : OP_vue: tout=0.267 strict=0.080 (copie 0.92, inertie 0.92) | OP_tenue: tout=0.353 strict=0.163 (copie 0.84, inertie 0.84) | REL_vue: tout=0.190 strict=0.103 (copie 0.90, inertie 0.90) | REL_tenue: tout=0.410 strict=0.120 (copie 0.88, inertie 0.88) | OPID_seen: tout=0.277 strict=0.157 (copie 0.84, inertie 0.84)

## 6. Sondes (informatives) et portes
- M2_s1 : zRel→op 0.45(0.51) zRel→a=R(x,y) 0.59(0.63) zRel→b=R(y,x) 0.57(0.63) zOp→op 0.83(0.51) zOp→a=R(x,y) 0.68(0.63) zOp→b=R(y,x) 0.60(0.63)
- M2_s2 : zRel→op 0.79(0.51) zRel→a=R(x,y) 0.65(0.63) zRel→b=R(y,x) 0.58(0.63) zOp→op 0.92(0.51) zOp→a=R(x,y) 0.55(0.63) zOp→b=R(y,x) 0.62(0.63)
- M2_s3 : zRel→op 0.32(0.51) zRel→a=R(x,y) 0.63(0.63) zRel→b=R(y,x) 0.59(0.63) zOp→op 0.34(0.51) zOp→a=R(x,y) 0.62(0.63) zOp→b=R(y,x) 0.65(0.63)
- M3_s1 : zRel→op 0.31(0.51) zRel→a=R(x,y) 0.61(0.63) zRel→b=R(y,x) 0.58(0.63) zOp→op 0.37(0.51) zOp→a=R(x,y) 0.61(0.63) zOp→b=R(y,x) 0.61(0.63)
- M3_s2 : zRel→op 0.28(0.51) zRel→a=R(x,y) 0.73(0.63) zRel→b=R(y,x) 0.61(0.63) zOp→op 0.52(0.51) zOp→a=R(x,y) 0.56(0.63) zOp→b=R(y,x) 0.55(0.63)
- M3_s3 : zRel→op 0.42(0.51) zRel→a=R(x,y) 0.65(0.63) zRel→b=R(y,x) 0.67(0.63) zOp→op 0.61(0.51) zOp→a=R(x,y) 0.49(0.63) zOp→b=R(y,x) 0.61(0.63)
- M4_s1 : zRel→op 0.22(0.51) zRel→a=R(x,y) 0.66(0.63) zRel→b=R(y,x) 0.58(0.63) zOp→op 1.00(0.51) zOp→a=R(x,y) 0.39(0.63) zOp→b=R(y,x) 0.63(0.63)
- M4_s2 : zRel→op 0.17(0.51) zRel→a=R(x,y) 0.68(0.63) zRel→b=R(y,x) 0.58(0.63) zOp→op 1.00(0.51) zOp→a=R(x,y) 0.39(0.63) zOp→b=R(y,x) 0.44(0.63)
- M4_s3 : zRel→op 0.20(0.51) zRel→a=R(x,y) 0.41(0.63) zRel→b=R(y,x) 0.58(0.63) zOp→op 1.00(0.51) zOp→a=R(x,y) 0.61(0.63) zOp→b=R(y,x) 0.44(0.63)
- M6_s1 : zRel→op 0.86(0.51) zRel→a=R(x,y) 0.45(0.63) zRel→b=R(y,x) 0.59(0.63) zOp→op 0.71(0.51) zOp→a=R(x,y) 0.56(0.63) zOp→b=R(y,x) 0.59(0.63)
- M6_s2 : zRel→op 0.73(0.51) zRel→a=R(x,y) 0.81(0.63) zRel→b=R(y,x) 0.61(0.63) zOp→op 0.09(0.51) zOp→a=R(x,y) 0.65(0.63) zOp→b=R(y,x) 0.63(0.63)
- M6_s3 : zRel→op 0.73(0.51) zRel→a=R(x,y) 0.56(0.63) zRel→b=R(y,x) 0.63(0.63) zOp→op 0.11(0.51) zOp→a=R(x,y) 0.61(0.63) zOp→b=R(y,x) 0.56(0.63)

## 7. IID par relation / par opération
- M0_s1 : relations [0.965, 0.998, 0.998, 0.987, 0.995, 1.0] ; opérations [0.992, 0.997, 0.982]
- M0_s2 : relations [0.993, 1.0, 0.993, 0.993, 0.998, 0.995] ; opérations [0.994, 0.996, 0.999]
- M0_s3 : relations [1.0, 0.992, 0.995, 1.0, 1.0, 1.0] ; opérations [0.998, 1.0, 0.994]
- M1_s1 : relations [0.998, 0.995, 0.998, 0.973, 0.967, 0.997] ; opérations [0.986, 0.998, 0.983]
- M1_s2 : relations [0.993, 0.997, 0.98, 0.995, 0.997, 1.0] ; opérations [0.989, 0.999, 0.997]
- M1_s3 : relations [0.998, 0.998, 0.993, 0.997, 0.998, 0.995] ; opérations [0.996, 0.997, 0.998]
- M2_s1 : relations [0.983, 1.0, 0.99, 0.988, 0.922, 0.992] ; opérations [0.969, 0.988, 0.99]
- M2_s2 : relations [1.0, 0.995, 0.993, 0.97, 0.993, 1.0] ; opérations [0.986, 0.997, 0.999]
- M2_s3 : relations [0.998, 1.0, 1.0, 1.0, 0.997, 0.992] ; opérations [0.997, 0.999, 0.999]
- M3_s1 : relations [0.99, 0.995, 1.0, 0.992, 0.998, 0.993] ; opérations [0.996, 0.996, 0.991]
- M3_s2 : relations [0.99, 1.0, 1.0, 0.987, 1.0, 0.963] ; opérations [0.987, 1.0, 0.986]
- M3_s3 : relations [0.98, 0.995, 0.998, 0.995, 0.993, 0.98] ; opérations [0.982, 0.998, 1.0]
- M4_s1 : relations [0.498, 0.483, 0.487, 0.87, 0.482, 0.543] ; opérations [0.581, 0.49, 0.591]
- M4_s2 : relations [0.533, 0.525, 0.495, 0.895, 0.51, 0.468] ; opérations [0.556, 0.516, 0.657]
- M4_s3 : relations [0.49, 0.463, 0.522, 0.892, 0.49, 0.528] ; opérations [0.589, 0.488, 0.591]
- M6_s1 : relations [1.0, 0.988, 1.0, 1.0, 0.993, 1.0] ; opérations [0.994, 1.0, 1.0]
- M6_s2 : relations [1.0, 1.0, 0.993, 1.0, 1.0, 1.0] ; opérations [0.998, 1.0, 1.0]
- M6_s3 : relations [1.0, 0.988, 1.0, 1.0, 0.992, 1.0] ; opérations [0.997, 1.0, 0.992]
