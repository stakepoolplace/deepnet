# REPORT V21 — REP-DIST-01 (rejeu + distillation) — 2026-12-06

Protocole figé : `PREREGISTRATION_V21_REPDIST01.md` (`freeze-repdist01.txt`), 3 graines, chaîne IDENT → REL_ID → NONID_D1 → NONID_E1, 1 500 pas/étape, tampon 200/tâche passée, 50 % du lot rejoué. Analyse : `repdist/analyze_repdist.py` (lecture seule des journaux). Les deux campagnes sont rapportées **séparément**.
Attention : les secondes ne sont pas comparables entre bras (certaines exécutions sur le PC distant ≈ 3× plus rapide) ; seul le coût de stockage et de relecture est comparé.

## Campagne 1 — protocole original (`repdist/main`, 21 exécutions, 4 étapes)
Exactitude finale par tâche (moyenne 3 graines), après l'étape 3 :
| Bras | A IDENT | B REL_ID | C NONID_D1 | D NONID_E1 | Rétention (A,B,C) | Plasticité (maîtrise ≥ 0,97 par étape, nb. graines/3, étapes 1–3) | Doubles stockés | Relectures |
|---|---|---|---|---|---|---|---|---|
| R0 (aucune) | 0,109 | 0,153 | 0,939 | 0,999 | **0,400** (oubli reproduit) | 3/3, 3/3, 3/3 | 0 | 0 |
| R1u (rejeu uniforme) | 0,943 | 0,856 | 0,981 | 0,989 | 0,927 | 3,3,3 | 6 600 | 72 000 |
| R1d (diversifié) | 0,934 | 0,890 | 0,972 | 0,994 | 0,932 | 3,3,3 | 6 600 | 72 000 |
| R1p (priorisé) | 0,946 | 0,884 | 0,964 | 0,991 | 0,931 | **0**, 3, 3 | 6 600 | 72 000 |
| R2 (distillation logits) | 0,977 | 0,932 | 0,984 | 0,999 | **0,964** | 2, 3, 3 | 48 000 (×7,3) | 72 000 |
| R3 (distillation cachée) | 0,972 | 0,920 | 0,985 | 0,988 | **0,959** | 2, 3, 3 | 45 000 (×6,8) | 72 000 |
| J (conjoint, borne) | 1,000 | 0,984 | 0,987 | 0,986 | 0,990 | 0/3 à l'étape 1 selon le critère de maîtrise | — | — |

Application des critères figés :
- Oubli reproduit (R0 0,40 < 0,70) → campagne évaluable.
- Stratégies de rejeu vs R1u : R1d +0,005, R1p +0,004 (< 0,03) → **aucun effet de stratégie démontré**. R1p : maîtrise de REL_ID non atteinte dans 0/3 graines à l'étape 1 (non ≥ 2/3) → plasticité dégradée ; rétention non inférieure à R1u − 0,03 (respectée).
- Distillation vs R1u : R2 +0,037 (min graines 0,955 > max R1u 0,947) → **critère satisfait** ; R3 +0,032 (min 0,949 > max 0,947, marge 0,002) → satisfait de justesse. Effets modestes (≈ 3–4 points, 3 graines), plasticité à l'étape 1 de 2/3 (seuil respecté, moins bonne que R1u 3/3). **Coût : stockage ≈ 7× celui du rejeu simple** (V logits ou état caché par expérience), mêmes relectures. Pas de conclusion sur la généralisation au-delà de ces tâches ni sur un mécanisme.
- Borne conjointe J : meilleure rétention (0,990) ; aucun bras de consolidation ne l'atteint.

## Campagne 2 — protocole « corrigé » IDENT_REV (`repdist/corr`, 9 exécutions R1u/R2/R3, 5 étapes)
**Non évaluable pour la révision** : voir `ERRATUM_V21_REPDIST01_IDENT_REV.md` (la cible inversée n'existe pas dans l'espace des candidats ; IDENT_REV = 0,000 dans les 9 exécutions, instrument défectueux). Rétention finale après les 5 étapes (IDENT retiré du tampon puis étape dégénérée) : R1u 0,783, R2 0,814, R3 0,860 (ordre R3 > R2 > R1u, mais composante B/C avec forte dispersion entre graines, ex. R2 0,762–0,899) ; plasticité 0,80/0,73/0,73 ; relectures 96 000. Ce n'est pas une mesure de révision de connaissance erronée ni du coût d'un tel service ; aucune conclusion sur « révision ». Une version corrigée nécessite un nouveau préenregistrement.

## Synthèse (les quatre dimensions demandées)
Rétention : distillation > rejeu simple ≈ rejeu diversifié/priorisé (modeste). Plasticité : préservée par R1u/R1d ; légèrement dégradée par R1p (étape 1) et R2/R3 (2/3 graines). Révision : **non évaluée** (défaut d'instrument). Coût supplémentaire de la distillation : ≈ 7× en doubles stockés, sans relecture supplémentaire. Aucune combinaison avec EWC/MEM-01 ; rien de confirmatoire sur d'autres chaînes.
