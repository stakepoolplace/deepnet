# PRÉENREGISTREMENT V21 — HCMT-01 pilote 1 (composition ; hiérarchie contre plat à opérateur TREE apparié) — 2026-12-07
Rédigé **avant toute exécution** du pilote, après l'échelle P0–P6 et P3bis (`REPORT_V21_HCMT_LADDER.md`), qui en fixent le régime évaluable (COMP, unités fournies). **Exploratoire** (pilote borné) ; aucune partition réservée (C1–C4, cogd, test du générateur, jeux ARC) n'est utilisée ; HcmtWorld : mondes 1–3 (le monde 0 a servi au développement).

## 1. Question
Le succès de H3+local sur la composition (P3bis) vient-il de l'opérateur TREE, du niveau conceptuel (attention entre unités locales), ou de l'objectif de prédiction conceptuelle ? (directive §5–§7 : capacité, calcul et supervision appariés ; un avantage hiérarchique ne s'attribue pas sans témoin plat à supervision comparable).

## 2. Bras (tous : unités PROVIDED = frontières exactes fournies, information privilégiée déclarée ; données COMP ; perte de jeton + réponse)
| Bras | Spéc. `HcmtRun` | Description | Paramètres |
|---|---|---|---|
| A | `H0B` | plat (4 blocs REL) + plongement des frontières | 187 790 |
| B | `T0` | A + TREE sur les états de fin d'unité (causaux), additionné à l'état final | 187 790 |
| C | `T0P` | B + prédiction de l'unité suivante (InfoNCE, cible EMA des moyennes locales) — supervision appariée à E | 189 918 |
| D | `H3+local+nocpt` | hiérarchie (unités locales, attention conceptuelle 2 blocs REL) + TREE, **sans** prédiction conceptuelle (analogue de H1) | 184 998 |
| E | `H3+local` | D + prédiction conceptuelle (analogue de H2) | 184 998 |
| F | `H3+local`, unités `SURPRISAL` | E avec frontières autonomes (N2) — secondaire, non privilégié | 184 998 |

Monde ∈ {1, 2, 3} × graine ∈ {1, 2} → 36 exécutions. Lot 16, lr 1e-3 (préchauffage 100).

## 3. Budget
Règle du protocole : B = 1,5 × maîtrise maximale observée en développement, dans [3 000 ; 24 000]. Maîtrise (≥ 0,95 VAL) de H3+local en P3bis : 2 500 → 3 750, arrondi au pas d'évaluation supérieur : **B = 4 000 mises à jour**, évaluation toutes les 500. Identique pour tous les bras.

## 4. Mesures
- **Principale** : VAL/COMP final (FINAL_PAR_TYPE, 200 épisodes).
- **Généralisation** : TEST_COMBOS/COMP (bigrammes retenus), TEST_STRUCT/COMP (structures plus longues).
- **Concept (§7)** : substitution (synonyme / autre fonction), sondes d'identité, interventions (sans TREE, neutralisation, seule dernière unité), effondrement (E_sd, cos), prédiction conceptuelle contre bigramme.
- **Coût** : maj. jusqu'à 0,95 VAL ; secondes.

## 5. Évaluabilité (G1)
Un bras est **évaluable** dans une exécution si TRAIN/COMP ≥ 0,90. Un contraste n'est interprété que si au moins un des deux bras est évaluable dans ≥ 4/6 exécutions ; sinon « non évaluable ».

## 6. Contrastes principaux (appariés par monde × graine, n = 6)
| Contraste | Question | Critère de soutien |
|---|---|---|
| K4 = B − A | TREE dans un plat | |
| **K1 = D − B** | niveau conceptuel (unités locales + attention) à TREE et frontières égaux | moyenne ≥ +0,10 **et** ≥ 5/6 paires positives, sur VAL/COMP **et** sur TEST_STRUCT/COMP |
| **K2 = E − D** | objectif de prédiction conceptuelle | idem |
| **K3 = E − C** | hiérarchie + concept contre plat + TREE + prédiction appariée | idem |
| I = (E − D) − (C − B) | interaction objectif × architecture | rapportée seulement |
Écart moyen ≤ 0,03 en valeur absolue avec les deux bras évaluables → « pas de différence détectée » (pas une équivalence). Intervalles bootstrap (paires, 10 000 tirages) rapportés.
F (secondaire) : F − E rapporté (coût de l'autonomie des frontières).

## 7. Arrêts et suites
- Si E n'est pas évaluable dans ≥ 4/6 exécutions : le succès de P3bis n'est pas répliqué ; pas d'extension H4–H6 ; rapport non évaluable pour K1–K3.
- Si B (plat + TREE) atteint E à ±0,03 sur VAL et TEST_STRUCT : le succès est attribué à l'opérateur TREE, pas à la hiérarchie ; pas d'extension architecturale.
- Extension H4–H6 (descendant, REL associatif, projections) seulement si K1 ou K3 est soutenu, par un nouveau préenregistrement.
- Pas de nouvelle variante après observation sans addendum déclaré.

## 8. Exécution
- Classes : `/tmp/icl-rel72` (empreintes dans `hcmt/pilot1/freeze.txt`) ; `HcmtTest` 42/42 sur rel71 (rel72 = rel71 + intervention « sans TREE » rapportée pour les plats).
- Calcul : local (≤ 5 processus, priorité inchangée) et PC de Gabin (autorisé par l'utilisateur le 2026-12-07 ; ≤ 4 processus, priorité BelowNormal). Estimation 3–4 h.
- Journaux : `hcmt/pilot1/<bras>_w<monde>_s<graine>.log` ; analyse `hcmt/pilot1/analyse.py` ; rapport `REPORT_V21_HCMT_PILOT1.md`.
