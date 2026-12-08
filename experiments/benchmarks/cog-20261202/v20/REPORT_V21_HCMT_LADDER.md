# RAPPORT V21 — HCMT-01 : échelle d'apprenabilité P0–P6 et diagnostic de composition P3bis — 2026-12-07
**Diagnostic** (monde 0, graine 1, une exécution par condition). Préenregistrement `PREREGISTRATION_V21_HCMT_LADDER.md`, addenda A1 (porte P0 ramenée au plafond oracle, déclarée après valeurs intermédiaires à 500 maj.) et A2 (P3bis, déclaré après l'échelle, avant tout pilote). Journaux `hcmt/ladder/J*.log` ; classes `/tmp/icl-rel68` (J1–J8) et `/tmp/icl-rel69` (J9–J13). Unités fournies (PROVIDED, information privilégiée) sauf J8 (surprise N2).

## 0. Verdict
| Porte | Seuil | Résultat |
|---|---|---|
| P0 prédiction intra-mot | ≥ 0,836 (A1) | ✓ 0,847 (J1) ; 0,83–0,86 dans toutes les exécutions |
| P1 identité de forme | ≥ 0,95 | ✓ 0,992 (J1) ; identité fonctionnelle (synonyme retenu) 0,00 sans réponse (J1), 1,00 avec réponse (J3, J7, J11) |
| P2 prédiction conceptuelle sans effondrement | ≥ bigramme − 0,05 (0,342) ; E_sd ≥ 0,2 ; cos ≤ 0,9 | ✓ 0,411 contre 0,392 ; E_sd 0,92, cos 0,12. **Gain sur le bigramme faible (+0,02)** |
| P3 composition | VAL/COMP ≥ 0,77 | ✗ à 6 000 : H0 0,49, H2+local 0,48 ; P3bis : **✓ H3+local 1,00** (≥ 0,95 dès 2 500) ; ✗ H0 16k 0,61, H2+local 16k 0,57, H0+cons 0,69, H2+local+cons 0,72 |
| P4 association | VAL/ASSOC ≥ 0,42 | ✓ H0 1,00 ; H5+local 1,00 |
| P5 mélange des quatre types | COMP ≥ 0,77, ASSOC ≥ 0,42, CTX ≥ 0,73, ASSOC_COMP ≥ 0,46 | ✗ H0 (0,41/0,40/0,94/0,21) ; ✗ H2+local (0,19/1,00/0,84/0,18) |
| P6 unités par surprise (N2) | ≥ J7 − 0,10 par type | ✗ ASSOC 0,32 contre 1,00 ; COMP, CTX, ASSOC_COMP satisfaits (mais COMP et ASSOC_COMP au plancher dans les deux) |

**Conclusion.**
- La composition affine n'est apprise, dans ce budget, **que par la hiérarchie à unités locales avec l'opérateur TREE (H3+local)** : VAL, combinaisons retenues et structures plus longues (TEST_STRUCT) à 1,00 ; intervention « sans TREE » −0,32.
- Ni plus de budget (16 000) ni les états intermédiaires privilégiés (`+cons`) ne permettent au plat ou à H2+local d'atteindre la porte.
- Ce succès ne peut pas être attribué à la hiérarchie : **aucun témoin plat ne disposait de TREE**. D'où le pilote 1 (`PREREGISTRATION_V21_HCMT_PILOT1.md`) avec témoins plats munis du même opérateur.
- Le mélange (P5) n'est pas apprenable à 6 000 : le pilote porte sur COMP seul ; ASSOC, CTX et le mélange restent hors pilote.

## 1. Résultats finaux (VAL ; généralisation TEST_COMBOS / TEST_STRUCT / NEW_REALIZ)
| Exéc. | Condition, données, maj. | COMP | ASSOC | CTX | ASSOC_COMP | Remarques |
|---|---|---|---|---|---|---|
| J1 | H2+local+noans, ALL, 6k | — | — | — | — | intra 0,847 ; concept 0,411 (bigramme 0,392) |
| J2 | H0, COMP, 6k | 0,47 (0,19/0,16/0,20) | | | | |
| J3 | H2+local, COMP, 6k | 0,39 (0,20/0,20/0,22) | | | | neutralisation −0,07 |
| J4 | H0, ASSOC, 6k | | 1,00 (–/0,75/0,09) | | | |
| J5 | H5+local, ASSOC, 6k | | 1,00 (–/0,80/0,20) | | | sans lecture associative −0,04 |
| J6 | H0, ALL, 6k | 0,38 | 0,37 | 0,99 (0,18/0,94) | 0,19 | |
| J7 | H2+local, ALL, 6k | 0,19 | 0,99 (–/0,57) | 0,90 (0,11/0,67) | 0,17 | neutralisation −0,46 |
| J8 | H2+local, N2, ALL, 6k | 0,25 | 0,34 | 0,98 (0,03/0,89) | 0,22 | |
| J9 | H0, COMP, 16k | 0,59 (0,29/0,24/0,17) | | | | |
| J10 | H2+local, COMP, 16k | 0,53 (0,22/0,18/0,23) | | | | |
| J11 | **H3+local, COMP, 8k** | **1,00 (1,00/1,00/0,20)** | | | | sans TREE −0,32 ; neutralisation −0,28 ; synonyme 1,00, autre fonction 0,09 |
| J12 | H0+cons, COMP, 8k | 0,69 (0,38/0,19/0,18) | | | | privilégié |
| J13 | H2+local+cons, COMP, 8k | 0,71 (0,46/0,15/0,25) | | | | privilégié |

- Exactitude finale sur 200 épisodes par case (FINAL_PAR_TYPE) ; les courbes d'évaluation (150 épisodes) diffèrent de ±0,03.
- NEW_REALIZ et NEW_WORLD restent proches du hasard partout (≈ 0,2) : le nouveau lexique n'est pas acquis en contexte (attendu, non visé).
- Le CTX contrefactuel (cohérence) : H0 ALL 0,94, H2+local ALL 0,80, N2 0,93.

## 2. Lecture
- **Ce qui est appris** : prédiction des jetons, identité de forme, prédiction conceptuelle sans effondrement (faiblement au-dessus du bigramme), récupération associative (plat comme REL), contexte.
- **Composition** : le seul régime qui réussit combine unités locales, attention conceptuelle et TREE. Avant le pilote, le facteur responsable (TREE seul, ou TREE sur des unités conceptuelles) n'est pas identifié.
- **Relais de niveau 0** : sans unités locales, J3/J10 utilisent peu le niveau conceptuel (neutralisation −0,07/−0,12).
- **Surprise (N2)** : contexte conservé, association perdue (0,34) ; les frontières autonomes ne suffisent pas à l'association dans ce budget.

## 3. Limites
Une graine, un monde ; A1 déclaré après valeurs intermédiaires ; P3bis déclaré après l'échelle ; unités fournies (privilégiées) partout sauf J8 ; pas de témoin plat avec TREE avant le pilote.
