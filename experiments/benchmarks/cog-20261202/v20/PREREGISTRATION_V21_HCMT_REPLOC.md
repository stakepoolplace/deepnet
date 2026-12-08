# PRÉENREGISTREMENT V21 — HCMT REP-LOC (L0–L3) — 2026-12-07, après le pilote 1, avant toute exécution REP-LOC
- Fondé sur `PROTOCOL_V21_HCMT_REPLOC.md` (conditions, mesures) et sur les résultats du pilote 1 (`REPORT_V21_HCMT_PILOT1.md` : K1/K3 soutenus, K2 non soutenu).
- **Diagnostic exploratoire** ; aucune partition réservée.

## Plan
- Bras (COMP, unités fournies, TREE conservé, 4 000 maj. comme le pilote 1, capacité appariée par `HcmtRun.make`) :
  - L0 `H3+local` ;
  - L1 `H3+local+tC` ;
  - L1′ `H3` (unités non locales) ;
  - L2 `H3+local+tEC` ;
  - L3 `H3+local+tSK`.
- Mondes 1–3 × graines 1–2 = 30 exécutions, `-Dhcmt.repdiag=true`.
- L0 rejoue le bras E du pilote 1 avec les classes `/tmp/icl-rel75` : identique hors du chemin L1–L3. La reproduction de E est un contrôle.

## Évaluabilité
L0 évaluable (TRAIN/COMP ≥ 0,90) dans ≥ 4/6 exécutions. Sinon, campagne non évaluable.

## Contrastes (appariés, n = 6 ; critère : moyenne ≥ 0,10 en valeur absolue et ≥ 5/6 paires dans le même sens, sur VAL/COMP **et** TEST_STRUCT/COMP ; |Δ| ≤ 0,03 → pas de différence détectée)
- R1 = L1 − L0 (contextualisation complète par l'attention conceptuelle).
- R1′ = L1′ − L0 (unités non locales : contamination par le préfixe).
- R2 = L2 − L0 (enrichissement contextuel).
- R3 = L3 − L1 (le noyau stable appris restaure-t-il ce que la contextualisation coûte ?). Interprété seulement si R1 est soutenu dans le sens négatif.
- R4 = L3 − L0 (rapporté).

## Mesures liées (descriptives)
Par bras, rapportées sans critère : cos_meme_mot, cos_synonymes − cos_autres, contamination_voisin / changement_propre, sondes (fonction, pente, décalage), cos_TREE_synonyme, sonde_unites_sur_TREE, sonde_TREE_sur_TREE.
Corrélation (Spearman, 30 exécutions) entre cos_meme_mot, contamination et TEST_STRUCT : exploratoire.

## Exécution
- Classes `/tmp/icl-rel75` (local) et copie autonome `/tmp/icl-rel75r` (PC de Gabin, ≤ 4 processus, BelowNormal) ; empreintes dans `hcmt/reploc/freeze.txt`.
- Analyse : `hcmt/reploc/analyse.py`, dérivée de celle du pilote 1, écrite avant les résultats.
- Rapport : `REPORT_V21_HCMT_REPLOC.md`.
