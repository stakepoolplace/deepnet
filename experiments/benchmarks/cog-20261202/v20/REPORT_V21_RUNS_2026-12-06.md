# Rapport des exécutions V21 (2026-12-05/06)

Toutes exploratoires préenregistrées, partitions de diagnostic uniquement ; C1–C4, D2, cogd, split de test du générateur et jeux ARC réservés non touchés ; aucun commit/push.

| Lot | Exécutions | Résultat | Verdict |
|---|---|---|---|
| EWC-02 (`REPORT_V21_EWC02.md`) | 9 (E1–E3 × λ ∈ {0,001 ; 0,01 ; 0,1}, 1 graine) + audit d'échelles | transition nette 0,01 (aucune protection) → 0,1 (protection partielle avec perte de plasticité) | pas de compromis exploitable ; EWC grande échelle suspendu |
| MEM-01 pilote (`REPORT_V21_MEM01.md`) | 18 (M0, M1, M2, M3, M4, M6 × 3 graines, 200k, partition E1) | COMP 0,52–0,68 (M6_s2 0,795 isolé), majorité mémorisation par cellule ; M4 non évaluable (TRAIN ≈ 0,55) ; greffes strictes ≈ 0–0,2 | aucun signal ; M5/E2 non déclenchés ; hypothèse non soutenue, non réfutée |
| REP-01 (`REPORT_V21_REP01.md`) | 21 (7 conditions × 3 graines) | sans rejeu 0,39 ; R50 0,72 ; R200 0,93 ; R1000 0,98 ; conjoint 0,99 ; diversité réduite 0,87 | rejeu ≈ conjoint à 1000 expériences diversifiées |
| LAT-HOP (`REPORT_V21_LATHOP.md`) | 18 + 1 relance (CUR_s1 après erratum) | DISC 3/3 (1,000) ; CUR 2/3 (1,000, états latents utilisés : 0,16 si échangés) ; SOFT, COCO, PAUSE, T0 au raccourci (≈ 0,35) | mécanisme fonctionnel ; seul le curriculum apprend |
| Autotests | RelMem 23, Latent 26, GW-01 60, REP-DIST-01 17, EWC (Consolidation) 25 | tous OK | disponibilité technique |

Incidents : erratum CUR (évaluation à 99 étapes → crash, corrigé, relancé) ; deux erreurs de test GW-01 corrigées (contrôle G2 sur un paramètre inexistant ; test top-k perturbant une proposition exclue) ; aucun résultat comportemental affecté.
Non lancés : E, ICL-01b, ICL-02, LAT-01 principal, R-C, M5/E2, REP-DIST-01, GW-01 étape B.
En cours à l'écriture : GW-01 étape A (18 exécutions, 4 en parallèle, `gw01/A/`).
