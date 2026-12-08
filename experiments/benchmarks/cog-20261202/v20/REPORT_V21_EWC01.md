# V21 — Rapport EWC-01 (pilote comportemental borné, 1 graine, chaîne P2)

Préenregistrement : `PREREGISTRATION_V21_EWC01.md` (gelé, `freeze-ewc01.txt`). Code : `RelEwc.java`, `Consolidation.java` (générique, 25 contrôles `ConsolidationSelfTest`). Modèle plat 118 917 paramètres, graine 1, lot 32, lr 1e-3 ; Fisher SAMPLED, unité SEQUENCE, normalisation MEAN ; partitions de diagnostic uniquement (D1). C1–C4, ARC, cogd, test non touchés. Pilote d'une graine : **n'établit rien de confirmatoire**.

## 1. Étape 1 (E0, oubli) — `ewc01/ETAPE1_DECISION.txt`
- **P1 (LT_ID → SUC_ID → …)** : écartée au sens du préenregistrement (LT_ID maîtrisée au contrôle d'arrêt mais 0,965 < 0,97 sur le test) ; conservation non mesurable (l'oubli y est pourtant massif : 0,965 → 0,736 → 0,059, rapporté à titre indicatif).
- **P2 (IDENT → REL_ID → NONID_D1)** : toutes étapes maîtrisées ; **oubli mesurable reproduit** : IDENT 1,00 → 0,20 après REL_ID ; REL_ID 0,979 → 0,181 après NONID_D1. Chevauchement de Fisher A/B = 0,670 (P2), 0,71 (P1).
- Diagnostic de perturbation (bruit 0,1×RMS sur 1/5 % des poids) : **sans effet** (A = 1,000 partout) → non informatif sur la pertinence fonctionnelle de la Fisher ; une variante à bruit plus fort serait exploratoire (non lancée).

## 2. Étape 2 (P2) : exactitudes [IDENT, REL_ID, NONID_D1] après chaque étape
| condition | λ | après B (REL_ID) | maîtrisée ? (ex.) | après C (NONID_D1) | maîtrisée ? (ex.) | déplacement B/C | s B+C |
|---|---|---|---|---|---|---|---|
| E0 aucune | – | 0,200 / 0,979 / 0,188 | oui (30 720) | 0,099 / 0,181 / 0,990 | oui (20 480) | 8,52 / 6,22 | 348 |
| E1 L2 uniforme | 1 | 0,948 / 0,520 / 0,481 | non (80 000) | 0,908 / 0,510 / 0,519 | non (120 000) | 0,78 / 0,35 | 1 684 |
| E1 | 10 | 0,988 / 0,486 / 0,511 | non | 0,946 / 0,531 / 0,531 | non | 0,51 / 0,20 | 1 698 |
| E1 | 100 | 1,000 / 0,501 / 0,520 | non | 1,000 / 0,501 / 0,518 | non | 0,16 / 0,06 | 1 713 |
| E2 EWC classique | 1 | 1,000 / 0,741 / 0,433 | non | 1,000 / 0,728 / 0,538 | non | 6,11 / 4,44 | 1 692 |
| E2 | 10 | 1,000 / 0,551 / 0,504 | non | 1,000 / 0,560 / 0,504 | non | 4,15 / 5,98 | 1 697 |
| E2 | 100 | 1,000 / 0,593 / 0,511 | non | 1,000 / 0,588 / 0,528 | non | 3,88 / 5,26 | 1 714 |
| E3 Online (γ=0,9) | 1 | 1,000 / 0,741 / 0,433 | non | 0,996 / 0,688 / 0,543 | non | 6,11 / 4,52 | 1 687 |
| E3 | 10 | 1,000 / 0,551 / 0,504 | non | 1,000 / 0,536 / 0,501 | non | 4,15 / 5,92 | 1 712 |
| E3 | 100 | 1,000 / 0,593 / 0,511 | non | 1,000 / 0,586 / 0,524 | non | 3,88 / 5,27 | 1 441 |
| E5 rejeu (sans EWC) | – | 0,995 / 0,983 / 0,210 | oui (66 560) | 1,000 / 0,951 / 0,984 | oui (35 840) | 11,86 / 8,61 | 785 |
| J plafond conjoint | – | 1,000 / 0,984 / 0,185 (2 tâches) | – | 1,000 / 0,970 / 0,966 | – (180 000 ex.) | – | 2 232 |

Mémoire de consolidation (nombre de flottants) : classique 237 834 après B, 475 668 après C (linéaire en nombre de tâches) ; Online 237 834 constant (E3 après C). Pénalités terminales 0,04–1,7 (échelle MEAN-normalisée).

## 3. Lecture selon les règles préenregistrées
- **Aucune** condition de consolidation (E1, E2, E3, λ ∈ {1, 10, 100}) ne maîtrise REL_ID dans le plafond de 80 000 exemples (E0 : 30 720) : elles **conservent IDENT en cessant d'apprendre** (stabilité sans plasticité) — le cas explicitement exclu du « succès ». Au λ le plus faible testé (1), E2/E3 atteignent 0,74 sur REL_ID (non maîtrisée), pénalité la plus basse, déplacement du même ordre que E0 sur B.
- **λ retenu : aucun compromis exploitable.** Par règle : E4 (Fisher permutée au λ retenu de E2) **non lancée** (pas de λ retenu) ; **étape 3 (3 graines) non déclenchée** ; aucune extension.
- **E6** : seul E5 (rejeu) a un gain de conservation ≥ 0,10, mais il atteint le plafond J à 0,03 près (A 1,000 / 1,000 ; B 0,951 vs 0,970 → écart 0,019 ; C 0,984 vs 0,966) → **E6 non lancée** (règle préenregistrée). Remarque : E5 acquiert REL_ID en 66 560 exemples, soit 2,17 × E0 (au-dessus du seuil 2× si on lui appliquait la règle de λ ; E5 n'est pas une condition à λ).
- **Apport de la Fisher** : non évaluable (pas de compromis ; E2 n'est pas distingué de E1 par la conservation de A, et il n'a pas acquis B) ; Online vs classique : exactitudes quasi identiques à λ égal (E2 ≈ E3), mémoire constante vs linéaire ; différences trop petites et 1 graine.
- **Limites** : une graine, une chaîne, grille λ gelée {1, 10, 100} (λ < 1 non testé, aucun changement a posteriori) ; Adam bruite l'interprétation de la pénalité quadratique ; la maîtrise exigée est stricte (0,97) ; la révision n'est pas testée (stabilité des poids ≠ stabilité fonctionnelle du concept ; risque de figer erreurs/raccourcis non évalué). EWC par groupes : préparé dans `Consolidation` (groupes par préfixe de nom), coefficients non fixés.
- **Verdict EWC-01 (exploratoire)** : l'oubli catastrophique est reproduit et mesurable ; **EWC (classique et Online) ne fournit pas de compromis stabilité–plasticité exploitable sur cette chaîne à ces λ** ; le rejeu rétablit conservation et acquisition. Pas d'extension (mémoire V21 MEM-01, E6, étape 3) justifiée par ces résultats.
