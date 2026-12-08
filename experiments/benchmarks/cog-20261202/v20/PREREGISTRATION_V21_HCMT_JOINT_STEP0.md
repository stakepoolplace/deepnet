# PRÉENREGISTREMENT V21 — HCMT JOINT, étape 0 : apprenabilité séparée de chaque type (2026-12-07, nuit)
Rédigé **avant exécution**. Il applique l'étape 0 de `PROTOCOL_V21_HCMT_JOINT.md`, validée par l'utilisateur (directive « Fermeture fonctionnelle… », §6, priorité 3).
- **Statut : diagnostic** (monde 0 de développement, une graine).
- Aucune partition réservée n'est utilisée.
- J0–J5 **ne sont pas lancés** par ce document. Chacun demandera un gel propre (§5).

## 1. Question
Avant d'interpréter l'échec de l'apprentissage conjoint (P5), il faut savoir si **chaque type de tâche, seul, est apprenable par l'architecture retenue**. Les exécutions conjointes de l'échelle n'avaient pas TREE ; cette absence est une explication possible, mais elle n'est pas démontrée.
- Un type non maîtrisé seul est « non apprenable par cette architecture à ce budget ». Ce n'est pas un échec conjoint, et ce type est exclu des comparaisons J0–J5.

## 2. Exécutions (monde 0, graine 1, PROVIDED, plafond 6 000 maj., évaluation toutes les 500, lot 16, lr 1e-3)
| Code | Spéc. | Types |
|---|---|---|
| S0-H5-k | `H5+local` : TREE, descendant, lecture associative REL, unités locales, prédiction conceptuelle EMA (architecture principale du protocole) | k ∈ {COMP, ASSOC, CTX, ASSOC_COMP}, un type par exécution |
| S0-T0-k | `T0` : plat + frontières + TREE, capacité appariée à H3+local (témoin du protocole) | idem |

Soit **8 exécutions**.

Configuration :
- Points de contrôle sauvegardés (`-Dhcmt.save`) pour J1/J4 et pour les analyses de gradients ultérieures.
- Ligne `COUT` (`-Dhcmt.cost=true`) ; `-Dhcmt.repdiag=true` sur les exécutions COMP.
- Classes `/tmp/icl-rel78`, qui intègrent les corrections de l'audit Codex :
  - D1 : diagnostics sans effet sur l'état ;
  - D4 : configurations non supportées refusées ;
  - R2 : gel exact des moments d'Adam ;
  - ENTROPY strict.

Non-régression des classes rel78 :
- HcmtTest 42/42 ; HcmtJointTest 16/16 ; HcmtIdiomTest 20/20 ; HcmtFlatCtlTest 27/27 ; HcmtWorldTest sans échec ; HcmtAuditFixTest 28/28 (`hcmt/selftest-hcmt-auditfix.txt`) ;
- reproduction bit à bit du pilote 1 (D, monde 1, graine 1, 500 maj.).

## 3. Mesures et règles
- **Maîtrise** M_k : première évaluation avec VAL/k ≥ 0,95. Sans maîtrise à 6 000 : « non maîtrisé ». Pas de règle de plateau, pour éviter une décision ambiguë.
- On rapporte : TRAIN, VAL, TEST_COMBOS (sauf ASSOC), TEST_STRUCT, cohérence contrefactuelle CTX, interventions (sans TREE, sans lecture associative, sans descendant, neutralisation), coût (mises à jour, secondes, paramètres actifs).
- Le **budget conjoint de référence** vaut B_tot = Σ_k M_k sur les types maîtrisés par H5+local, arrondi au multiple de 500 supérieur. Il servira à J0–J5, préentraînements compris.
- Si ASSOC_COMP n'est pas maîtrisé seul, aucune conclusion de « coopération » ne sera tirée de J0–J5 pour ce type. On rapportera la juxtaposition ASSOC + COMP.

## 4. Gradients
Prévu après l'étape 0, sur les points de contrôle sauvegardés et des copies :
- gradients par **objectif** (tok, concept, ans) × **type** × **groupe de paramètres** ;
- référence de bruit : deux lots indépendants du même type ;
- outils : `HcmtDiag2.gradAudit` et `GradientDiagnostics` / `HcmtIndependentDiagnostics` de l'audit Codex (`/tmp/hcmt-independent-audit-20261207/audit/`), sur copies isolées.

Un conflit de gradients isolé n'est pas une explication causale. Seules des séries temporelles pendant J0, accompagnées d'une intervention, pourraient l'appuyer.

## 5. Suite (non lancée)
- J0 et l'audit des gradients pendant J0 : nouveau gel, après lecture de l'étape 0.
- J1–J5 : 1 graine, monde 0, diagnostic, dans l'ordre du protocole. Les coûts de préentraînement, de gel et de dégel sont comptés.

## 6. Fichiers
- Journaux : `hcmt/joint0/<code>.log` ; points de contrôle `hcmt/joint0/<code>.bin` (ignorés par Git ; à ne pas supprimer).
- Rapport : `REPORT_V21_HCMT_JOINT_STEP0.md`.
