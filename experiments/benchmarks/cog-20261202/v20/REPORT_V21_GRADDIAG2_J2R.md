# V21 GRADDIAG-2 · Volet J2R

80 sauvegardes complètes, soit 4 bras × 4 exécutions × 5 points. Chaque point porte sur 2 lots par type source et trois types. Les 480 contrôles N0 sont satisfaits. Les données ROUTE-01 sont dans REPORT_V21_GRADDIAG2.md.

Nombres de baisses / hausses détectées. Dans une même tâche, les deux comptent à amplitude 0,1. Entre tâches, la hausse exige les amplitudes 0,1 et 1, et la baisse est rapportée à 0,1. Les comparaisons portent sur des lots d'évaluation indépendants.

| Question | Lots sources | Adam réel | Adam neuf | Gradient direct |
|---|---:|---:|---:|---:|
| Q1 S à 4 500 | 8 | 0/0 | 6/0 | 4/0 |
| Q1 CALT à 1 500 | 8 | 6/0 | 7/0 | 8/0 |
| Q2 COMP en mélange | 40 | 21/0 | 28/0 | 17/0 |
| Q2 ASSOC → COMP en mélange | 40 | 9/2 | 3/12 | 5/8 |
| Q2 CTX → COMP en mélange | 40 | 11/2 | 16/1 | 11/2 |
| Q4 ASSOC → COMP dans S à 4 500 | 8 | 1/0 | 2/0 | 6/0 |
| Q4 ASSOC → COMP dans C à 4 500 | 8 | 0/6 | 0/6 | 0/4 |

Le tableau détaillé applique le parseur gelé avec les noms J2R adaptés par lien symbolique. Les lots, dates et graines partagent des trajectoires. Les comptes décrivent des pas isolés et ne démontrent pas un mécanisme causal sur la trajectoire.

[Analyse complète](hcmt/relais-codex-20261209/graddiag2_j2r_analyse.txt)
