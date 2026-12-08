# PRÉENREGISTREMENT V21 — HCMT P6-ASSOC : frontières découvertes, association et substituabilité corrigée (2026-12-07, nuit)
Rédigé **avant exécution**. Il applique `PROTOCOL_V21_HCMT_P6ASSOC.md`, validé par l'utilisateur (directive « Fermeture fonctionnelle… », §7, priorité 4). Le protocole est complété sur trois points :
- les contrats causaux de segmentation (audit Codex D2) ;
- la substituabilité corrigée sur une réplique du bras F (audit R5) ;
- un ordre de lancement.

**Statut : diagnostic** (mondes 1–3, une graine). Aucune partition réservée n'est utilisée.

**Lancement** : après l'étape 0 de JOINT et la campagne CLOSURE/STAB, pour ne pas multiplier les campagnes simultanées. Le gel (`hcmt/p6assoc/freeze.txt`) sera produit au lancement, avec des classes identiques aux sources décrites ici. Toute modification de code d'ici là donnera lieu à un addendum.

## 1. Contrats causaux de segmentation (déclarés)
| Contrat | Source | Information utilisée pour la frontière après le jeton t | Vérification |
|---|---|---|---|
| **hors ligne** (oracle) | PROVIDED | frontières vraies, privilégiées | — |
| **avec latence 1** | SURPRISAL (N2) | surprise du jeton t+1 : la décision n'est prise qu'à la réception de t+1 | `HcmtAuditFixTest` : logits du niveau 0 ≤ t et frontières ≤ t−1 identiques pour un même préfixe |
| **stricte** | ENTROPY (nouveau) | entropie prédictive en t (jetons ≤ t seulement) | frontières ≤ t et logits ≤ t identiques pour un même préfixe |

Une frontière confirmée par une observation future n'influence aucune prédiction antérieure : le descendant ne consulte que des segments achevés, et le test le vérifie pour tous les contrats. La réponse est produite à la fin de l'épisode, après toutes les observations.

## 2. Exécutions
**Bloc P6 (ASSOC seul, 6 000 maj., évaluation toutes les 500, `-Dhcmt.p6diag=true -Dhcmt.cost=true`)**

| Bras | Spéc. | Unités |
|---|---|---|
| P-H5 | `H5+local` | PROVIDED |
| N-H5 | `H5+local` | SURPRISAL |
| S-H5 | `H5+local` | ENTROPY |
| P-H3 | `H3+local` | PROVIDED |
| N-H3 | `H3+local` | SURPRISAL |

Mondes 1–3 × graine 1, soit **15 exécutions**.

**Bloc F′ (substituabilité corrigée, cadre déclaré)** : `H3+local` SURPRISAL, COMP, 4 000 maj. Réplique du bras F du pilote 1, avec `-Dhcmt.subst2=true -Dhcmt.repdiag=true -Dhcmt.closure=true`, mondes 1–3 × graine 1, soit **3 exécutions**.
- Les résultats du pilote 1 (bras F, y compris la mesure de substitution non discriminante) **ne sont pas modifiés**.
- F′ est une nouvelle mesure, rapportée à part.

## 3. Mesures (p6Diag, 400 épisodes VAL ASSOC) et attribution
| Cause | Mesure | Oracle indépendant |
|---|---|---|
| erreurs de frontières | précision / rappel des frontières découvertes | — |
| erreurs à l'évaluation seulement | exactitude avec vraies frontières imposées au modèle entraîné avec N2 ou ENTROPY | oracle des frontières **à l'évaluation** |
| représentation des unités découvertes | P-H5 contre N-H5 (même architecture, même budget) ; sondes d'identité | oracle des frontières **à l'entraînement** |
| fusion ou scission clé/valeur | parts « fusionnées » / « scindées » / « propres » et exactitude conditionnelle | — |
| distances relatives | exactitude selon la distance requête → paire (en unités vraies) | — |
| interface REL | H5 (lecture associative REL) contre H3 (attention conceptuelle seule), et intervention « sans lecture associative » | — |
| stabilité de l'identité | transplantation inter-contextes de l'unité requête | **oracle de représentation** |
| interface avec TREE | F′ : fermeture (`CLOSURE`) et substitution corrigée sur unités découvertes, avec alignement par plages | — |

Règles d'attribution, fixées avant observation :
- **Segmentation suffisante** si l'oracle à l'évaluation ramène N-H5 à ≤ 0,05 de P-H5.
- **Représentation des unités apprises avec frontières découvertes en cause** si l'oracle à l'évaluation ne suffit pas, alors que P-H5 réussit (≥ 0,95).
- **Fusion/scission en cause** si l'exactitude « propre » − « fusionnée » ≥ 0,30 et si la part fusionnée ≥ 0,20.
- **Stabilité en cause** si la transplantation inter-contextes fait chuter l'exactitude de ≥ 0,20 chez N-H5 et de < 0,05 chez P-H5.
- Une meilleure segmentation n'est **pas** supposée résoudre l'association. Chaque cause est lue séparément ; plusieurs peuvent être retenues.

Contrats : S-H5 − N-H5 mesure le coût du passage de la latence 1 à la stricte causalité. Ce n'est pas un contraste de soutien.

## 4. Fichiers
- Journaux : `hcmt/p6assoc/<bras>_w<monde>.log`.
- Rapport : `REPORT_V21_HCMT_P6ASSOC.md`.

## Addendum A (2026-12-08, 2 h 10) — lancement
- Lancé après l'analyse complète de JOINT 0, CLOSURE/STAB et MLC-S2 A4 (directive « Préservation… »). Plan inchangé : 15 exécutions P6 + 3 F′.
- **Classes** : `/tmp/icl-rel81` (local) et `C:\gw01run\tmp\icl-rel81r` (PC de Gabin). Seule différence de code depuis la rédaction : l'intervention inactive par défaut `Interv.ovTIdx/ovTRow` (addendum A de CLOSURE), sans effet sur `p6Diag` ni sur l'entraînement. D reproduit le pilote 1 bit à bit ; tests rel81 tous verts (`hcmt/closure/freeze.txt`).
- **Essai technique** (40 maj., monde 1) : `p6Diag` fonctionne avec ENTROPY et SURPRISAL.
- **Répartition** : P6 alterné local / PC de Gabin (≤ 4 processus, BelowNormal) ; F′ en local.
- Les règles d'attribution du §3 seront appliquées telles quelles. Le script d'analyse sera figé avant toute lecture des journaux.
