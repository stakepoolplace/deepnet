# V21 J2R · Réplication de l’ordre d’acquisition

16 exécutions menées au terme à 9 000 mises à jour, soit quatre par bras. Le plan croise deux mondes et deux graines par monde. Le pilote J2 est exclu des décomptes. Les 11 premières exécutions avaient terminé avant le redémarrage du PC de Gabin. Parmi les cinq restantes, quatre ont été interrompues et une était encore en file. Les cinq ont été relancées depuis zéro avec les arguments et classes gelés. Les traces interrompues sont conservées sur la machine distante.

Chaque case rapporte VAL / TEST_STRUCT. La colonne J2-1 exige VAL ≥ 0,95 sur les trois tâches. Les durées incluent les conditions de charge locales de la machine distante.

## Monde 0

| Exécution | COMP VAL/TS | ASSOC VAL/TS | CTX VAL/TS | J2-1 | sonde TREE | CLOSURE composé | secs |
|---|---|---|---|---|---|---|---|
| J2R-C-w0s2 | 1.000/0.995 | 0.365/0.120 | 0.980/0.905 | non | 1.000 | 1.000 | 1793 |
| J2R-C-w0s3 | 0.985/0.955 | 0.300/0.110 | 0.935/0.835 | non | 0.993 | 0.980 | 1785 |
| J2R-CALT-w0s2 | 0.995/0.925 | 0.995/0.830 | 0.995/0.890 | oui | 1.000 | 0.974 | 2527 |
| J2R-CALT-w0s3 | 0.705/0.305 | 0.995/0.815 | 0.905/0.780 | non | 0.958 | 0.422 | 2628 |
| J2R-M-w0s2 | 0.630/0.345 | 0.995/0.800 | 0.975/0.985 | non | 0.901 | 0.389 | 2004 |
| J2R-M-w0s3 | 0.940/0.665 | 1.000/0.705 | 1.000/1.000 | non | 1.000 | 0.799 | 1995 |
| J2R-S-w0s2 | 0.090/0.105 | 0.165/0.085 | 1.000/0.970 | non | 0.577 | 0.069 | 2021 |
| J2R-S-w0s3 | 0.050/0.070 | 0.145/0.120 | 0.995/0.945 | non | 0.535 | 0.073 | 2028 |

## Monde 1

| Exécution | COMP VAL/TS | ASSOC VAL/TS | CTX VAL/TS | J2-1 | sonde TREE | CLOSURE composé | secs |
|---|---|---|---|---|---|---|---|
| J2R-C-w1s1 | 1.000/0.975 | 0.345/0.110 | 0.955/0.915 | non | 1.000 | 0.989 | 1801 |
| J2R-C-w1s2 | 1.000/0.965 | 0.350/0.145 | 0.895/0.745 | non | 1.000 | 1.000 | 1912 |
| J2R-CALT-w1s1 | 0.955/0.595 | 1.000/0.925 | 0.915/0.745 | non | 1.000 | 0.773 | 2745 |
| J2R-CALT-w1s2 | 0.495/0.245 | 0.995/0.840 | 0.920/0.835 | non | 0.604 | 0.291 | 2011 |
| J2R-M-w1s1 | 0.560/0.460 | 0.995/0.805 | 0.965/0.960 | non | 0.647 | 0.486 | 2023 |
| J2R-M-w1s2 | 0.965/0.730 | 0.385/0.175 | 1.000/0.975 | non | 1.000 | 0.835 | 2141 |
| J2R-S-w1s1 | 0.065/0.085 | 0.245/0.070 | 0.980/0.955 | non | 0.561 | 0.068 | 2032 |
| J2R-S-w1s2 | 0.080/0.075 | 0.160/0.110 | 1.000/0.930 | non | 0.558 | 0.101 | 2147 |

## Règles de réplication

- RR-1 blocage COMP→ASSOC : S sans ASSOC ≥0,95 en phase 2 : 4/4 ; CALT ASSOC ≥0,95 en phase 1 : 4/4 → RÉPLIQUÉ
- RR-2 coexistence partielle CALT (ASSOC≥0,95 et COMP≥0,50) : 3/4 → RÉPLIQUÉE ; dont COMP maîtrisé (≥0,95) : 2/4
- RR-3 C : COMP≥0,95 en fin 4/4 ; ASSOC non acquis 4/4 → RÉPLIQUÉ
- RR-4 échec de COMP en mélange (<0,50) : 0/4 → non répliqué
- RR-5 M : multifonction 0/4 ; TS≥0,80 sur les trois : 0/4
- RR-5 S : multifonction 0/4 ; TS≥0,80 sur les trois : 0/4
- RR-5 C : multifonction 0/4 ; TS≥0,80 sur les trois : 0/4
- RR-5 CALT : multifonction 1/4 ; TS≥0,80 sur les trois : 1/4

Les étapes d’acquisition et de conservation, les expositions disponibles et les coûts figurent dans [l’analyse gelée appliquée aux 16 exécutions](hcmt/relais-codex-20261209/j2r_analyse.txt). Les empreintes des fichiers rapatriés et historiques sont dans le [manifeste](hcmt/relais-codex-20261209/j2r_sha256.txt). Les courbes décrivent les acquisitions aux évaluations espacées de 500 mises à jour. Les conclusions portent sur ces mondes et ces régimes.
