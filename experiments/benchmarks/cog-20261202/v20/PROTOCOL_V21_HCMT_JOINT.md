# PROTOCOLE V21 — HCMT JOINT : audit de l'échec de l'apprentissage conjoint (P5) et régimes J0–J5 — préparation, 2026-12-07
**Non gelé, non lancé** (pas de campagne lourde avant la fin du pilote 1). Outils implémentés et testés techniquement (§5).

## 1. Constat (échelle P0–P6, `REPORT_V21_HCMT_LADDER.md`)
- Séparément, à 6 000 maj. : ASSOC 1,00 (H0, H5+local) ; CTX 0,94–0,99 ; COMP 1,00 seulement pour H3+local (P3bis).
- Conjointement (ALL, 6 000 maj.) : H0 0,38/0,37/0,99/0,19 ; H2+local 0,19/0,99/0,90/0,17 (COMP/ASSOC/CTX/ASSOC_COMP).
- Aucune exécution conjointe n'utilisait TREE : **une part de l'échec P5 est déjà expliquée par l'absence de l'opérateur de composition**. L'audit porte donc d'abord sur une architecture qui réunit tous les modules nécessaires.

## 2. Architecture et apprenabilité séparée (étape 0, préalable)
- Architecture principale : **H5+local** (TREE, descendant, lecture associative REL) ; variante H6+local (projections contextuelles) ; témoin plat T0 (plat + TREE, capacité appariée).
- Étape 0 : chaque type seul (COMP, ASSOC, CTX, ASSOC_COMP), monde 0, graine 1, plafond 6 000 → maîtrise M_k (≥ 0,95 VAL ou plateau). Coût = Σ M_k (budget de référence du conjoint). Si un type n'est pas maîtrisé seul par l'architecture, il est exclu des comparaisons conjointes (non apprenable ≠ échec conjoint).

## 3. Régimes (même architecture, même budget total de mises à jour B_tot = Σ M_k arrondi, préentraînement **compris**)
| Code | Régime | `HcmtRun` |
|---|---|---|
| J0 | conjoint depuis zéro (mélange uniforme des types) | types `ALL` (ou liste maîtrisée) |
| J1 | préentraînement séparé dans le même réseau (un type par étape, budget M_k), puis conjoint | `SEQ:…` sauvegardé (`-Dhcmt.save`), puis `-Dhcmt.load=f` + `ALL` |
| J2 | curriculum cumulatif (types ajoutés et mélangés) | `CUM:…` |
| J3 | étapes successives avec rejeu d'épisodes stockés (20 %, tampon par étape) | `SEQR:…` |
| J4 | modules préentraînés dans des **réseaux séparés** (TREE ← réseau COMP, lecture associative ← réseau ASSOC, projections ← réseau CTX), chargés et **gelés** ; tronc (jetons, niveau 0, niveau conceptuel) initialisé depuis le réseau COMP et entraînable | `-Dhcmt.load="cmp.bin:tok.,s0.,lv1.proj,lv1.lnz,lv1.st,lv1.tree;asc.bin:lv1.assoc"` `-Dhcmt.freeze=lv1.tree,lv1.assoc` |
| J5 | J4 avec **dégel progressif** (TREE à B/4, lecture associative à B/2) | `-Dhcmt.unfreeze=<B/4>,<B/2>` |
- Coûts rapportés : mises à jour et secondes de préentraînement + intégration ; secondes d'inférence par épisode.
- J4/J5 : les coûts des trois réseaux de préentraînement sont comptés.

## 4. Mesures
- **Par type** : VAL, TEST_STRUCT, courbes (oubli : chute d'un type déjà maîtrisé).
- **Compatibilité immédiate** (J1, J4) : exactitude par type juste après chargement, avant tout pas conjoint. Des fonctions maîtrisées séparément sont-elles compatibles lorsqu'elles partagent des représentations ?
- **Coopération neuronale** (≠ modules juxtaposés) : ASSOC_COMP exige récupération puis composition ; interventions sur ASSOC_COMP (sans lecture associative, sans TREE, neutralisation). Une réussite ASSOC et COMP sans ASSOC_COMP = juxtaposition, pas coopération.
- **Gradients** (`-Dhcmt.gradaudit=500`, `HcmtDiag2.gradAudit`) : par type et par groupe de paramètres partagés (s0., lv1.proj, lv1.st, lv1.tree, lv1.assoc, lv1.cp, lv1.pred, ans., tok.) : normes (déséquilibre), cosinus entre types (conflits si < 0), **référence de bruit** = cosinus entre deux lots indépendants du même type.
- **Représentations intermédiaires** : `repDiag` (identité, contamination, compatibilité TREE ↔ niveau) en fin de J0 contre réseau COMP seul.
- **Chemins de transmission** : interventions par module et par type.

## 5. Outils (implémentés, testés techniquement)
- `Hcmt.freeze/unfreeze/restoreFrozen` (gel exact : valeurs restaurées après chaque pas), `saveParams/loadParams` (par préfixes, vérification des tailles), `gradVec` (gradient moyen d'une liste d'épisodes par préfixe).
- `HcmtRun` : propriétés `hcmt.load`, `hcmt.freeze`, `hcmt.unfreeze`, `hcmt.save`, `hcmt.gradaudit`, `hcmt.repdiag`, `hcmt.p6diag`.
- `HcmtDiag2.gradAudit`.
- Contrôles : `HcmtJointTest` (gel exact, sauvegarde/chargement à l'identique, gradient par type non nul et reproductible).

## 6. Décision et arrêts (à geler)
- Étape 0 d'abord (4 exécutions, ~2 h). Puis J0 et l'audit des gradients seuls (1 graine) : si l'audit montre des conflits (cosinus entre types < référence de bruit − 0,2 sur un groupe partagé) ou un déséquilibre de normes > ×5, la cause est consignée avant J1–J5.
- J1–J5 : 1 graine, monde 0, diagnostic ; pas de campagne multi-graines sans nouveau préenregistrement.
- Aucune conclusion de « coopération » sans ASSOC_COMP ≥ porte P5 (0,46) et intervention causale.
