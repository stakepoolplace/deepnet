# Suivi de l'audit indépendant HCMT (Codex, 2026-12-07) — état au 2026-12-07, nuit
Source de l'audit : `/tmp/hcmt-independent-audit-20261207/audit/REPORT_AUDIT_HCMT_V21.md`. C'est un instantané isolé ; les numéros de ligne y renvoient aux sources copiées.

Principes :
- Aucune classe utilisée par une campagne gelée n'a été modifiée : les campagnes en cours utilisent des classes compilées et figées (`/tmp/icl-rel72`, `rel75`, `rel76`).
- Les corrections sont dans les sources actives et compilées à partir de `/tmp/icl-rel78`.
- Les classes Codex (`Mat`, `Ops`, `Tape`, `ParamStore`, `ContextualAttention`) ne sont **pas** modifiées. L'accès aux moments d'Adam passe par une nouvelle classe, `fr.rcrn.neural.ad.AdamState`.

## Défauts démontrés
| Id | Constat (Codex) | Statut | Correction / non-régression | Effet sur les résultats existants |
|---|---|---|---|---|
| D1 | Diagnostics de gradients modifiant l'état auxiliaire (banque InfoNCE, mémoire de stabilité, gradients existants) | **confirmé, corrigé** | `want(k, only)` : une composante exclue n'est plus calculée. `gradNorms` et `gradVec` restaurent la banque, la mémoire de stabilité et les gradients. Tests : banque inchangée, gradients préexistants intacts, répétabilité avec banque non vide, indépendance à l'ordre (`HcmtAuditFixTest`, 6 contrôles) | Aucun : `gradaudit` n'a été activé dans aucune campagne rapportée |
| D2 | Frontière N2 (SURPRISAL) après t dépendant du jeton t+1 | **confirmé ; requalifié en contrat « latence 1 »** | Contrat déclaré : la décision est prise à la réception de t+1. **Testé** : pour un même préfixe, les logits du niveau 0 aux positions ≤ t sont identiques (descendant, local, REL, ASSOC). Les frontières ≤ t−1 le sont aussi (SURPRISAL) ; ≤ t (ENTROPY, PROVIDED). Nouvelle source **ENTROPY** strictement causale : entropie prédictive en t | Les revendications N2 antérieures portent sur une segmentation **avec latence 1**, pas stricte. Aucune prédiction antérieure n'est influencée (test) |
| D3 | La neutralisation ne supprime pas l'information structurelle (longueur, J, nombre de compositions) | **confirmé (formulation)** | Distinguer neutralisation de **contenu** et neutralisation de **structure**. ARCHITECTURE_HCMT01 §10 est corrigée en ce sens | Les baisses rapportées sous neutralisation restent valides comme neutralisation de contenu. L'affirmation « aucun contournement structurel » est retirée |
| D4 | segUp=POLICY sans branche (repli silencieux sur LEARNED) ; PROVIDED sans `ends2` replié silencieusement | **confirmé, corrigé** | POLICY et ENTROPY aux niveaux ≥ 2 : `UnsupportedOperationException`. Repli PROVIDED compté (`upFallback`), comportement inchangé pour la reproductibilité. Tests : 3 contrôles | Aucune campagne n'a utilisé segUp=POLICY ; le repli PROVIDED ne concerne que les épisodes sans phrases (lv2p, échelle) |

## Risques
| Id | Risque | Statut | Traitement |
|---|---|---|---|
| R1 | Paramètres alloués ≠ paramètres actifs | **confirmé** | Ligne `COUT` (`-Dhcmt.cost=true`) : alloués, actifs (gradient non nul sur 16 épisodes, jumeau), nœuds du ruban, ms. FLATCTL rapporte les deux comptes. Exemple : D a 184 998 paramètres alloués et 167 240 actifs ; C (selfc) 150 776 actifs, avec Q/K conceptuels inactifs par construction |
| R2 | Adam : moments non gelés ; deux appels d'Adam avec POLICY | **confirmé, corrigé (gel), option (politique)** | `step()` protège valeurs **et** moments des paramètres gelés ; leurs gradients sont exclus du clipping. Option `isolatePolicy` (défaut : comportement historique, documenté) : `policyStep` ne déplace aucun autre paramètre et `step()` ne touche plus la politique. L'horloge de correction de biais reste globale (limite). Tests : 6 contrôles |
| R3 | Objectifs et cibles non uniformes entre niveaux ; banque commune | confirmé (documentaire) | Inventaire par niveau à faire avant toute étude multiniveau. Banque par niveau non implémentée ; aucune revendication multiniveau en cours |
| R4 | Interfaces latentes non équivalentes (E, Ev, C, T, S) | pris en compte | FLATCTL et REP-LOC distinguent E, C, T. CLOSURE-01 teste l'interchangeabilité composé ↔ unité par transplantation causale, pas par cosinus |
| R5 | Substitution satisfaite par un modèle constant | **confirmé, mesure corrigée** | `HcmtSubst` (`-Dhcmt.subst2=true`) : paires contrefactuelles, deux réponses justes exigées, autre fonction choisie pour que l'oracle change, alignement par plages et couverture rapportée. Test : un modèle constant obtient 0 sur le discriminant. Les résultats de `substitution` du pilote 1 restent inchangés et sont déclarés non discriminants |
| R6 | Faux négatifs contrastifs (occurrences identiques, synonymes) ; top-1 parmi les unités observées | pris en compte | Préparation de l'instrument de prédiction conceptuelle (`PREPARATION_V21_CPRED.md`) : multi-positifs par forme et par fonction, plafond d'identifiabilité d'indice, prédiction libre contre sélection |

## Hypothèses (H1–H3)
- **H1** : P5 causé par des conflits d'objectifs. Ouverte. L'étape 0 de JOINT est lancée (apprenabilité séparée). Les gradients par objectif, type et groupe seront mesurés pendant J0 avec banque restaurée (D1) et référence de bruit.
- **H2** : D − B du pilote ne départage pas une cause unique. Acceptée ; FLATCTL décompose regroupement / unités / attention conceptuelle.
- **H3** : la validité d'un segment ne suffit pas à en faire une unité utile. Acceptée ; elle rejoint l'audit CONS-UNIT2 (AUC 0,47).

## Non-régression des classes corrigées (`/tmp/icl-rel78` puis `rel79`)
- HcmtAuditFixTest 28/28.
- HcmtTest 42/42, HcmtJointTest 16/16, HcmtIdiomTest 20/20, HcmtFlatCtlTest 27/27, HcmtClosureTest 21/21.
- D (pilote 1, monde 1, graine 1) reproduit **bit à bit** à 500 mises à jour avec rel78.
