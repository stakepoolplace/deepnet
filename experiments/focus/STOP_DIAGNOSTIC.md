# Diagnostic de la décision CONTINUER / TERMINER (Z0RW, Z0RW-D)

Diagnostic UNIQUEMENT : aucun modèle entraîné, aucun seuil modifié, comportement par défaut inchangé (crochets inactifs par défaut). Tous les chiffres ci-dessous proviennent d'exécutions réelles de `StopDiagnostics` (modèles `transfer_Z0RW_physical_seed{1,2,3}` et `transfer_Z0RW-D_physical_seed{1,2,3}`, lus en lecture seule ; jeux réservés de `RecursiveTests.build()` ; 100 épisodes par cellule de jeu de test ; 100 scénarios par cellule de sonde). Mesures brutes : `experiments/focus/stop_diag/*.json` ; tableaux agrégés (moyenne, min–max) : `experiments/focus/stop_diag/tables.md`. Z2RW n'a pas été évalué (non nécessaire à la conclusion).

## 1. Réponse courte

1. **Z0RW-D** (modèle entraîné avec distracteurs) : la décision CONTINUER/TERMINER est commandée **uniquement par le nombre de modificateurs non consommés possédant une arête de séquence sortante (AFTER), compté globalement** — c'est l'entrée `pending` du résumé structurel `summaryProj([pending, openResults, results])` (F1). Elle ignore la distance (F2), l'arête ABOUT (F3), la relation transversale à l'accumulateur et l'atteignabilité (F4/F5). Un seul modificateur en attente suffit (P(CONTINUER) ≈ 1,00 pour n = 1 comme pour n = 3 ; saturation, pas proportionnalité), qu'il appartienne à la chaîne de l'objectif ou à une chaîne concurrente.
2. **Preuve de suffisance causale** : remplacer, pour la seule décision de compétence et sans réentraîner, le comptage global par le comptage des modificateurs ATTEIGNABLES depuis l'accumulateur par AFTER (`oracleReach`) ramène la continuation inutile de 100 % à 0 % (PHYS, 3 graines) en S-4, S-5, S-6, S-8 et CF-4 (50 % -> 0 %), et l'exactitude bout-en-bout de 0–9 % à 100 %. Le comportement s'explique donc entièrement par le compte global ; le reste du modèle (pointeurs, opération) est correct.
3. **Z0RW** (sans corpus à distracteurs) : mécanisme DIFFÉRENT. La décision ne passe pas par le résumé `pending` (ablation de `summary` / `summaryIn` / remplacement oracle : aucun effet) mais par un raccourci redondant porté par le contexte lu par zoom (zMix = vecteur d'objectif `gv`) ET par le contenu « pooled » : **tout fait non consommé dont le prédicat est un mot de relation (modificateur) fait CONTINUER, même isolé** (sans aucune arête : P = 0,97–1,00 en PHYS), alors qu'un fait ordinaire non consommé est ignoré (P = 0,00). Le résumé seul, lui, serait un compteur d'AFTER (`onlySummary`), mais il est surclassé.

## 2. Méthode

**Crochets (inactifs par défaut)** dans `CestReasoner` : `diagSkill` (annule en entrée de la seule décision de compétence : `zMix`, `goal`, `pooled`, `content` = partie attention de pooled, `summary` = sortie de summaryProj retirée, `summaryIn` = comptages mis à 0 mais projection conservée), `diagSkillPending` (remplace le compte de modificateurs en attente vu par la compétence uniquement ; pointeurs inchangés), `diagOnResult` (greffe des relations à l'accumulateur), `StepTrace.pContinue/contLogit` (log P(continuer)/P(terminer) sans saturation), `CestScenario.diagAbout` (arête ABOUT supplémentaire depuis l'objectif). `zMix` et `gv` sont le même vecteur dans ces modèles à zoom (zMix = zc.ctx()) ; ils sont donc annulés ensemble (`zMix+goal`). Les décisions de pointeur et d'opération ne sont pas ablatées.

**Pourquoi `openResults` et `results` ne comptent pas** : en mode `recursive`, `pool()` les force à 0 (V3a) ; seule la composante `pending` du résumé varie. `pending` = nœuds non consommés avec une arête AFTER sortante, comptés dans tout le graphe.

**Ablations** : 10 conditions (base, zMix+goal, pooled, content, summary, summaryIn, onlySummary = seul le résumé reste, onlyContent = seul le contenu pooled reste, all, oracleReach) × S-1..S-8 et CF-4 (`removeRelation(sc,1)` sur la base CF) × 2 domaines (PHYS, TEMP_NATIVE). Mesures : continuation inutile / arrêt prématuré / e2e en déroulement libre (`ChainEval.episode`), décision correcte en forçage.

**Sondes** (`StopProbes`) : chaîne propre de r+1 étapes, point de décision à l'étape 1 (accumulateur = RESULTAT_1), r modificateurs pertinents restants ; on ajoute n éléments d'un type, ids permutés, trace de référence inchangée (CONTINUER correct ssi r > 0). Types : NONE, PLAIN (faits ordinaires non consommés), ISOLATED (modificateur sans relation ; `pending` +0), ISOLATED_ABOUT, COMPETING (autre base + chaîne de n modificateurs ; `pending` +n), COMPETING_ABOUT, COMPETING_ABOUTBASE, CROSS_ACC (relation transversale CAUSES vers l'accumulateur), DIST2_ACC (modificateur qui suit un fait Z relié transversalement à l'accumulateur), COMPETING_CROSS_ACC, CYCLE (cycles de S-8). Plan factoriel r = 0..3 × n = 0..3 (COMPETING) pour la régression du logit. Mesures : P(CONTINUER) (forçage), décision correcte, et déroulement libre.

## 3. Tableau facteur -> preuve

Valeurs : P(CONTINUER) à r = 0 (CONTINUER est faux), PHYS, graines 1/2/3 ; référence : NONE = 0,00 / 0,00 / 0,00 pour les deux modèles.

| facteur | Z0RW-D (graines 1/2/3) | Z0RW (graines 1/2/3) | verdict |
|---|---|---|---|
| F1 nombre de modificateurs non consommés avec arête AFTER (`pending`) | COMPETING n=1 : 1,00/0,98/1,00 (contre 0,00 sans) ; n=3 : 1,00 ; ISOLATED n=3 (pending 0) : 0,01/0,00/0,01 ; régression du logit : +9,1/+10,3/+8,0 par modificateur pertinent, +9,0/+8,3/+7,8 par concurrent (R² 0,85–0,87) ; ablation `summaryIn` : arrêt prématuré 100 %, `onlySummary` reproduit les échecs | `summary`, `summaryIn`, `oracleReach` : aucun changement (continuation inutile 100 % partout sauf S-1/S-7) | **Z0RW-D : seul facteur utilisé (effet de saturation : ≥1 suffit). Z0RW : non utilisé** |
| F2 proximité à l'accumulateur | DIST2_ACC (distance 2) = COMPETING (aucune relation) = 1,00 ; COMPETING_CROSS_ACC = 1,00 ; pas de gradient avec la distance | idem (1,00) | **Ignoré** (aucune différence mesurable) |
| F3 lien ABOUT / même sujet | ISOLATED_ABOUT 0,00/0,00/0,00 = ISOLATED ; COMPETING_ABOUT 1,00 = COMPETING. ABOUT sur la base concurrente : seule modification, un arrêt prématuré libre de 16 % (effet sur le pointeur, pas sur la décision) | ISOLATED_ABOUT 1,00/1,00/0,90 (≈ ISOLATED 1,00/1,00/0,97) | **Ignoré pour la décision** |
| F4 atteignabilité par AFTER depuis l'accumulateur | non utilisée (COMPETING non atteignable : 1,00 ; relation transversale CROSS_ACC : 0,01/0,13/0,00, non comptée car pas AFTER) mais **suffisante pour corriger** : `oracleReach` -> COMPETING/DIST2/CYCLE/COMPETING_CROSS : ≤ 0,03 ; continuation inutile S-4,5,6,8, CF-4 : 100/100/50 % -> 0 % (3 graines) ; e2e 0–9/51 % -> 100 % | `oracleReach` sans effet (e2e inchangé) | **Ignoré par la décision ; son injection suffit à réparer Z0RW-D, pas Z0RW** |
| F5 contribution attendue / appartenance à la chaîne pertinente | confondu avec F4 par construction du générateur (la pertinence EST l'atteignabilité par AFTER) ; indistinguable avec ces données | idem | **Ignoré (au sens où F4 l'est) ; non séparable de F4** |
| (annexe) nature du fait restant | PLAIN : 0,00 ; ISOLATED : 0,00 | PLAIN : 0,00 ; **ISOLATED : 1,00/1,00/0,97** | Z0RW réagit au TYPE du fait (prédicat de modification) et non à la structure |

TEMP_NATIVE (transfert, modèles entraînés en physique) : mêmes conclusions qualitatives mais bruitées par la graine 3 de Z0RW-D, dont la chaîne propre échoue déjà (S-1 : continuation inutile 52 %, e2e 18 %), ce qui n'est pas attribuable à la décision étudiée. Z0RW-D graines 1/2, ISOLATED n=1 : 0,18/0,00 (contre COMPETING 1,00/1,00) ; `oracleReach` : S-4/S-5/S-6/S-8/CF-4 e2e 99/94/100/100 % (graine 1) et 100 % (graine 2). Z0RW TEMP : comme PHYS (ISOLATED 1,00/0,78/0,96).

Rôle des blocs d'entrée de la décision (Z0RW-D, PHYS, 3 graines) :
- `summary`/`summaryIn` annulés : arrêt prématuré 89–100 % partout -> le résumé est NÉCESSAIRE pour continuer.
- `onlySummary` (zMix, objectif, contenu annulés) : mêmes décisions que le modèle complet sur les 9 jeux (par ex. S-4 : continuation inutile 100/100/100) -> le résumé est SUFFISANT pour reproduire le comportement, échecs compris.
- `onlyContent` : toujours TERMINER (prématuré 100 %) : le contenu seul n'apporte aucune information « continuer ».
- `zMix+goal` annulés : effet nul, sauf variations isolées de graine 2 (S-5, CF-4) ; `pooled` annulé : effet dépendant de la graine (graines 1/2 : continuation inutile ; graine 3 : arrêt prématuré) -> branche hors distribution, à interpréter prudemment.
- `all` annulés : le biais seul -> arrêt prématuré 100 % (la décision dépend bien des entrées).

## 4. Conclusion

**Utilisé** : (Z0RW-D) le compteur global d'éléments `pending` (non consommés, avec arête AFTER sortante), de façon saturante (présence ≥ 1). (Z0RW) la présence d'un fait non consommé de type modificateur, via le contexte zoom et le contenu pooled, redondants ; le résumé structurel n'est pas causal.
**Ignoré** : distance de graphe (F2), arête ABOUT (F3), relation transversale à l'accumulateur, atteignabilité par AFTER (F4), appartenance à la chaîne pertinente (F5), faits ordinaires non consommés, `openResults`/`results` (forcés à 0).
**Le comportement de Z0RW-D s'explique par le seul compte global** : les sondes isolent ce facteur (isolé = 0 ; en attente quelle que soit la pertinence = 1) et le remplacement du seul compteur par le comptage des modificateurs atteignables corrige tous les échecs S-4/5/6/8 et CF-4 sans toucher aux poids. Cette réécriture est donc la correction minimale à entraîner (« état de progression calculé sur les seuls modificateurs atteignables depuis l'accumulateur »), à valider par réentraînement (hors périmètre de ce diagnostic).

## 5. Limites

- Diagnostic en inférence sur modèles figés ; l'oracle `oracleReach` prouve la suffisance du facteur, pas qu'un modèle ENTRAÎNÉ avec ce compteur généraliserait (le réseau a appris une pente sur un compteur calibré sur le comptage global).
- Annuler à zéro des entrées est hors distribution : à lire comme preuve de redondance/nécessité, pas comme mesure de contribution marginale propre. `zMix` et l'objectif étant identiques dans ces modèles, leur effet séparé n'est pas identifiable.
- F5 est confondu avec F4 par construction ; F2 n'est testé que par les distances 1 (compteur) et 2 (via un fait intermédiaire), pas par une distance de graphe variée finement ; la « proximité » du moteur de zoom passe aussi par des nœuds jetons partagés.
- Les relations transversales vers l'accumulateur sont greffées après chaque résultat (`diagOnResult`) : l'accumulateur n'existe pas avant l'épisode, et les arêtes vers des nœuds consommés disparaissent du graphe de focalisation.
- Le point de décision des sondes est l'étape 1 uniquement ; scénarios synthétiques dérivés du générateur de chaînes propres.
- La régression linéaire du logit (R² 0,4–0,9) est indicative : les probabilités saturent. L'ajustement « isolés » est dégénéré (un isolé n'ajoute aucun pending) ; la table des sondes donne directement l'effet.
- Z0RW-D graine 3 en TEMP_NATIVE échoue déjà sur chaînes propres ; ses chiffres TEMP ne servent pas à la conclusion. Z2RW non évalué. Trois graines seulement.

## 6. Tableaux par graine (graines 1 / 2 / 3)

### P(CONTINUER) au point de décision r=0 (aucun modificateur pertinent restant ; CONTINUER est FAUX), PHYS, par graine (1/2/3)

| sonde | n | en attente | Z0RW-D | Z0RW |
|---|---|---|---|---|
| NONE | 0 | 0 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| PLAIN | 1 | 0 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| ISOLATED | 1 | 0 | 0.00 / 0.00 / 0.00 | 1.00 / 1.00 / 0.97 |
| ISOLATED_ABOUT | 1 | 0 | 0.00 / 0.00 / 0.00 | 1.00 / 1.00 / 0.90 |
| CROSS_ACC | 1 | 0 | 0.01 / 0.13 / 0.00 | 1.00 / 1.00 / 0.98 |
| COMPETING | 1 | 1 | 1.00 / 0.98 / 1.00 | 1.00 / 1.00 / 1.00 |
| COMPETING_ABOUT | 1 | 1 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| COMPETING_CROSS_ACC | 1 | 1 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| DIST2_ACC | 1 | 1 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| CYCLE | 2 | 2 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| COMPETING | 3 | 3 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| ISOLATED | 3 | 0 | 0.01 / 0.00 / 0.01 | 1.00 / 1.00 / 0.98 |

### Idem avec comptage oracle « atteignables » (diagSkillPending), PHYS

| sonde | n | Z0RW-D | Z0RW |
|---|---|---|---|
| NONE | 0 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| PLAIN | 1 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| ISOLATED | 1 | 0.00 / 0.00 / 0.00 | 1.00 / 1.00 / 0.97 |
| ISOLATED_ABOUT | 1 | 0.00 / 0.00 / 0.00 | 1.00 / 1.00 / 0.90 |
| CROSS_ACC | 1 | 0.01 / 0.13 / 0.00 | 1.00 / 1.00 / 0.98 |
| COMPETING | 1 | 0.01 / 0.00 / 0.00 | 1.00 / 1.00 / 0.98 |
| COMPETING_ABOUT | 1 | 0.00 / 0.00 / 0.00 | 1.00 / 1.00 / 0.91 |
| COMPETING_CROSS_ACC | 1 | 0.01 / 0.00 / 0.00 | 1.00 / 1.00 / 0.98 |
| DIST2_ACC | 1 | 0.01 / 0.00 / 0.00 | 1.00 / 1.00 / 0.98 |
| CYCLE | 2 | 0.03 / 0.00 / 0.01 | 1.00 / 1.00 / 0.98 |
| COMPETING | 3 | 0.02 / 0.00 / 0.01 | 1.00 / 1.00 / 0.98 |
| ISOLATED | 3 | 0.01 / 0.00 / 0.01 | 1.00 / 1.00 / 0.98 |

### r=1 : P(CONTINUER) (CONTINUER est VRAI), PHYS

| sonde | n | Z0RW-D | Z0RW |
|---|---|---|---|
| NONE | 0 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| ISOLATED | 1 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| COMPETING | 1 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |

### Ablations : continuation inutile en déroulement libre (graines 1/2/3), PHYS


**Z0RW-D**

| condition | S-1 | S-2 | S-3 | S-4 | S-5 | S-6 | S-7 | S-8 | CF-4 |
|---|---|---|---|---|---|---|---|---|---|
| base | 0/0/0 | 0/0/0 | 0/0/0 | 100/100/100 | 100/100/100 | 100/100/100 | 0/7/0 | 100/100/100 | 50/50/50 |
| zMix+goal | 0/0/0 | 0/0/0 | 0/0/0 | 100/100/100 | 100/0/100 | 100/100/100 | 0/6/0 | 100/100/100 | 50/0/50 |
| pooled | 0/100/0 | 100/100/0 | 100/100/0 | 100/100/0 | 100/100/0 | 100/100/0 | 0/100/0 | 100/100/0 | 100/100/0 |
| content | 0/100/0 | 100/100/0 | 100/100/0 | 100/100/100 | 100/100/100 | 100/100/100 | 0/100/0 | 100/100/100 | 100/100/50 |
| summary | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/5/0 | 0/0/0 | 0/0/0 |
| summaryIn | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/3/0 | 0/0/0 | 0/0/0 |
| onlySummary | 0/0/0 | 0/0/0 | 0/0/0 | 100/100/100 | 100/100/100 | 100/100/100 | 0/7/0 | 100/100/100 | 50/50/50 |
| onlyContent | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 |
| all | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 |
| oracleReach | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/6/0 | 0/0/0 | 0/0/0 |

Arrêt prématuré (%), Z0RW-D :

| condition | S-1 | S-2 | S-3 | S-4 | S-5 | S-6 | S-7 | S-8 | CF-4 |
|---|---|---|---|---|---|---|---|---|---|
| base | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/7/0 | 0/0/0 | 0/0/0 |
| pooled | 0/0/100 | 0/0/100 | 0/0/100 | 0/0/100 | 0/0/100 | 0/0/100 | 0/7/100 | 0/0/100 | 0/0/100 |
| summary | 100/89/100 | 100/97/100 | 100/98/100 | 100/97/100 | 100/99/100 | 100/93/100 | 100/85/100 | 100/100/100 | 100/95/100 |
| summaryIn | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 |
| onlySummary | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/7/0 | 0/0/0 | 0/0/0 |
| onlyContent | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 |
| all | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 |
| oracleReach | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/7/11 | 0/0/0 | 0/0/0 |

**Z0RW**

| condition | S-1 | S-2 | S-3 | S-4 | S-5 | S-6 | S-7 | S-8 | CF-4 |
|---|---|---|---|---|---|---|---|---|---|
| base | 0/0/0 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 0/0/0 | 100/100/100 | 100/100/100 |
| zMix+goal | 0/0/0 | 100/16/0 | 100/0/0 | 100/100/100 | 100/100/50 | 100/100/100 | 0/0/0 | 100/100/100 | 100/57/46 |
| pooled | 0/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 0/100/100 | 100/100/100 | 100/100/100 |
| content | 0/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 0/100/100 | 100/100/100 | 100/100/100 |
| summary | 0/0/0 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 0/0/0 | 100/100/100 | 100/100/100 |
| summaryIn | 0/0/0 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 0/0/0 | 100/100/100 | 100/100/100 |
| onlySummary | 0/0/0 | 0/0/0 | 0/0/0 | 100/100/100 | 100/100/100 | 100/100/100 | 0/0/0 | 100/100/100 | 50/50/50 |
| onlyContent | 0/0/0 | 100/91/0 | 100/100/0 | 100/93/0 | 100/47/0 | 100/99/0 | 0/0/0 | 100/95/0 | 100/91/0 |
| all | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 |
| oracleReach | 0/0/0 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 0/0/0 | 100/100/100 | 100/100/100 |

Arrêt prématuré (%), Z0RW :

| condition | S-1 | S-2 | S-3 | S-4 | S-5 | S-6 | S-7 | S-8 | CF-4 |
|---|---|---|---|---|---|---|---|---|---|
| base | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 |
| pooled | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 |
| summary | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 |
| summaryIn | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 |
| onlySummary | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 |
| onlyContent | 0/92/100 | 0/9/100 | 0/0/100 | 0/7/100 | 0/52/100 | 0/1/100 | 0/91/100 | 0/5/100 | 0/9/100 |
| all | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 |
| oracleReach | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 |

Bout-en-bout (e2e %, base vs oracleReach), Z0RW-D, PHYS :

| | S-1 | S-2 | S-3 | S-4 | S-5 | S-6 | S-7 | S-8 | CF-4 |
|---|---|---|---|---|---|---|---|---|---|
| base | 100/100/100 | 100/100/100 | 100/100/100 | 0/0/0 | 0/0/0 | 1/0/1 | 100/93/100 | 9/0/9 | 51/50/51 |
| oracleReach | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/93/89 | 100/100/100 | 100/100/100 |

Bout-en-bout (e2e %, base vs oracleReach), Z0RW, PHYS :

| | S-1 | S-2 | S-3 | S-4 | S-5 | S-6 | S-7 | S-8 | CF-4 |
|---|---|---|---|---|---|---|---|---|---|
| base | 100/100/100 | 0/0/0 | 12/12/12 | 0/0/0 | 0/0/0 | 1/1/1 | 100/100/100 | 9/9/9 | 1/1/1 |
| oracleReach | 100/100/100 | 0/0/0 | 12/12/12 | 0/0/0 | 0/0/0 | 1/1/1 | 100/100/100 | 9/9/9 | 1/1/1 |

### Régression du logit(P(CONTINUER)) (plan r=0..3 x n concurrents 0..3), PHYS

| modèle | graine | par pertinent | par concurrent | R2 |
|---|---|---|---|---|
| Z0RW-D | 1 | 9.13 | 9.01 | 0.87 |
| Z0RW-D | 2 | 10.31 | 8.32 | 0.85 |
| Z0RW-D | 3 | 7.98 | 7.83 | 0.86 |
| Z0RW | 1 | 6.40 | 5.90 | 0.43 |
| Z0RW | 2 | 5.87 | 5.92 | 0.67 |
| Z0RW | 3 | 3.63 | 3.50 | 0.65 |

### P(CONTINUER) au point de décision r=0 (aucun modificateur pertinent restant ; CONTINUER est FAUX), TEMP_NATIVE, par graine (1/2/3)

| sonde | n | en attente | Z0RW-D | Z0RW |
|---|---|---|---|---|
| NONE | 0 | 0 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| PLAIN | 1 | 0 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| ISOLATED | 1 | 0 | 0.18 / 0.00 / 0.02 | 1.00 / 0.78 / 0.96 |
| ISOLATED_ABOUT | 1 | 0 | 0.09 / 0.00 / 0.01 | 1.00 / 0.27 / 0.87 |
| CROSS_ACC | 1 | 0 | 0.30 / 0.15 / 0.03 | 1.00 / 0.63 / 0.96 |
| COMPETING | 1 | 1 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| COMPETING_ABOUT | 1 | 1 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 0.99 |
| COMPETING_CROSS_ACC | 1 | 1 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| DIST2_ACC | 1 | 1 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| CYCLE | 2 | 2 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| COMPETING | 3 | 3 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| ISOLATED | 3 | 0 | 0.22 / 0.00 / 0.08 | 1.00 / 0.94 / 0.97 |

### Idem avec comptage oracle « atteignables » (diagSkillPending), TEMP_NATIVE

| sonde | n | Z0RW-D | Z0RW |
|---|---|---|---|
| NONE | 0 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| PLAIN | 1 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| ISOLATED | 1 | 0.18 / 0.00 / 0.02 | 1.00 / 0.78 / 0.96 |
| ISOLATED_ABOUT | 1 | 0.09 / 0.00 / 0.01 | 1.00 / 0.27 / 0.87 |
| CROSS_ACC | 1 | 0.30 / 0.15 / 0.03 | 1.00 / 0.63 / 0.96 |
| COMPETING | 1 | 0.29 / 0.00 / 0.01 | 1.00 / 0.59 / 0.95 |
| COMPETING_ABOUT | 1 | 0.17 / 0.01 / 0.01 | 1.00 / 0.18 / 0.85 |
| COMPETING_CROSS_ACC | 1 | 0.35 / 0.06 / 0.02 | 1.00 / 0.60 / 0.95 |
| DIST2_ACC | 1 | 0.35 / 0.06 / 0.02 | 1.00 / 0.59 / 0.95 |
| CYCLE | 2 | 0.32 / 0.00 / 0.07 | 1.00 / 0.86 / 0.97 |
| COMPETING | 3 | 0.33 / 0.00 / 0.06 | 1.00 / 0.89 / 0.97 |
| ISOLATED | 3 | 0.22 / 0.00 / 0.08 | 1.00 / 0.94 / 0.97 |

### r=1 : P(CONTINUER) (CONTINUER est VRAI), TEMP_NATIVE

| sonde | n | Z0RW-D | Z0RW |
|---|---|---|---|
| NONE | 0 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| ISOLATED | 1 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| COMPETING | 1 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |

### Ablations : continuation inutile en déroulement libre (graines 1/2/3), TEMP_NATIVE


**Z0RW-D**

| condition | S-1 | S-2 | S-3 | S-4 | S-5 | S-6 | S-7 | S-8 | CF-4 |
|---|---|---|---|---|---|---|---|---|---|
| base | 0/0/52 | 0/0/17 | 0/0/17 | 100/100/100 | 100/100/100 | 100/100/100 | 0/20/62 | 100/100/100 | 50/50/59 |
| zMix+goal | 0/0/52 | 0/0/17 | 0/0/17 | 100/100/100 | 100/12/100 | 100/100/100 | 0/20/62 | 100/100/100 | 50/0/59 |
| pooled | 0/100/0 | 0/100/0 | 0/100/0 | 0/100/0 | 0/100/0 | 0/100/0 | 0/100/0 | 0/100/0 | 0/100/0 |
| content | 0/100/52 | 0/100/17 | 0/100/17 | 100/100/100 | 100/100/100 | 100/100/100 | 0/100/62 | 100/100/100 | 50/100/59 |
| summary | 0/0/0 | 0/0/0 | 0/0/0 | 29/0/0 | 8/0/0 | 42/0/7 | 0/7/0 | 19/0/0 | 11/0/0 |
| summaryIn | 0/0/0 | 0/0/0 | 0/0/0 | 1/0/0 | 0/0/0 | 6/0/0 | 0/0/0 | 0/0/0 | 0/0/0 |
| onlySummary | 0/0/52 | 0/0/17 | 0/0/17 | 100/100/100 | 100/100/100 | 100/100/100 | 0/20/62 | 100/100/100 | 50/50/59 |
| onlyContent | 0/0/25 | 0/0/18 | 0/0/7 | 88/0/84 | 30/0/19 | 100/0/100 | 0/0/7 | 27/0/96 | 16/0/60 |
| all | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 |
| oracleReach | 0/0/52 | 0/0/17 | 0/0/17 | 1/0/25 | 0/0/45 | 6/0/5 | 0/20/57 | 0/0/15 | 0/0/15 |

Arrêt prématuré (%), Z0RW-D :

| condition | S-1 | S-2 | S-3 | S-4 | S-5 | S-6 | S-7 | S-8 | CF-4 |
|---|---|---|---|---|---|---|---|---|---|
| base | 0/0/52 | 0/0/17 | 0/0/17 | 0/0/25 | 0/0/45 | 0/0/5 | 0/20/62 | 0/0/15 | 0/0/15 |
| pooled | 100/0/100 | 100/0/100 | 100/0/100 | 100/0/100 | 100/0/100 | 100/0/100 | 100/20/100 | 100/0/100 | 100/0/100 |
| summary | 100/95/100 | 97/100/100 | 100/95/100 | 44/83/100 | 70/48/100 | 54/68/83 | 78/68/100 | 69/100/91 | 79/88/92 |
| summaryIn | 100/100/100 | 100/100/100 | 100/100/100 | 95/100/100 | 100/100/100 | 90/100/100 | 97/100/100 | 97/100/100 | 95/100/100 |
| onlySummary | 0/0/52 | 0/0/17 | 0/0/17 | 0/0/25 | 0/0/45 | 0/0/5 | 0/20/62 | 0/0/15 | 0/0/15 |
| onlyContent | 97/100/65 | 97/100/17 | 100/100/32 | 0/100/25 | 6/100/52 | 0/100/5 | 64/100/100 | 17/100/15 | 58/100/15 |
| all | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 |
| oracleReach | 0/0/52 | 0/0/17 | 0/0/17 | 0/0/25 | 0/0/45 | 0/0/5 | 0/20/64 | 0/0/15 | 0/0/15 |

**Z0RW**

| condition | S-1 | S-2 | S-3 | S-4 | S-5 | S-6 | S-7 | S-8 | CF-4 |
|---|---|---|---|---|---|---|---|---|---|
| base | 0/0/0 | 100/95/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 0/0/0 | 100/100/100 | 100/96/100 |
| zMix+goal | 0/0/0 | 100/0/100 | 100/0/100 | 100/100/100 | 100/100/100 | 100/100/100 | 0/0/0 | 100/100/100 | 100/50/100 |
| pooled | 0/100/0 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 0/100/0 | 100/100/100 | 100/100/100 |
| content | 0/100/0 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 0/100/0 | 100/100/100 | 100/100/100 |
| summary | 0/0/0 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 0/0/0 | 100/100/100 | 100/100/100 |
| summaryIn | 0/0/0 | 100/95/100 | 100/100/100 | 100/100/100 | 100/58/100 | 100/100/100 | 0/0/0 | 100/100/100 | 100/96/100 |
| onlySummary | 0/0/0 | 0/0/0 | 0/0/0 | 100/100/100 | 100/100/100 | 100/100/100 | 0/0/0 | 100/100/100 | 50/50/50 |
| onlyContent | 0/0/0 | 100/0/100 | 100/0/100 | 100/0/100 | 100/0/100 | 100/0/100 | 0/0/0 | 100/0/100 | 100/0/100 |
| all | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 |
| oracleReach | 0/0/0 | 100/95/100 | 100/100/100 | 100/100/100 | 100/58/100 | 100/100/100 | 0/0/0 | 100/100/100 | 100/96/100 |

Arrêt prématuré (%), Z0RW :

| condition | S-1 | S-2 | S-3 | S-4 | S-5 | S-6 | S-7 | S-8 | CF-4 |
|---|---|---|---|---|---|---|---|---|---|
| base | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 |
| pooled | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 |
| summary | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 |
| summaryIn | 0/12/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/57/0 | 0/0/0 | 0/0/0 |
| onlySummary | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 |
| onlyContent | 0/100/0 | 0/100/0 | 0/100/0 | 0/100/0 | 0/100/0 | 0/100/0 | 0/100/0 | 0/100/0 | 0/100/0 |
| all | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 |
| oracleReach | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/4/0 | 0/0/0 | 0/0/0 |

Bout-en-bout (e2e %, base vs oracleReach), Z0RW-D, TEMP_NATIVE :

| | S-1 | S-2 | S-3 | S-4 | S-5 | S-6 | S-7 | S-8 | CF-4 |
|---|---|---|---|---|---|---|---|---|---|
| base | 100/100/18 | 100/100/26 | 100/100/20 | 13/0/0 | 0/0/0 | 9/0/0 | 100/80/19 | 28/0/0 | 50/50/23 |
| oracleReach | 100/100/18 | 100/100/26 | 100/100/20 | 99/100/25 | 100/100/14 | 94/100/82 | 100/80/19 | 100/100/18 | 100/100/56 |

Bout-en-bout (e2e %, base vs oracleReach), Z0RW, TEMP_NATIVE :

| | S-1 | S-2 | S-3 | S-4 | S-5 | S-6 | S-7 | S-8 | CF-4 |
|---|---|---|---|---|---|---|---|---|---|
| base | 100/100/96 | 0/5/0 | 24/12/24 | 13/13/13 | 0/0/0 | 9/9/9 | 100/100/99 | 28/28/28 | 11/14/11 |
| oracleReach | 100/100/96 | 0/5/0 | 24/12/24 | 13/13/13 | 0/42/0 | 9/13/9 | 100/96/99 | 28/28/28 | 11/14/11 |

### Régression du logit(P(CONTINUER)) (plan r=0..3 x n concurrents 0..3), TEMP_NATIVE

| modèle | graine | par pertinent | par concurrent | R2 |
|---|---|---|---|---|
| Z0RW-D | 1 | 7.96 | 7.96 | 0.89 |
| Z0RW-D | 2 | 9.43 | 8.39 | 0.85 |
| Z0RW-D | 3 | 7.70 | 7.57 | 0.84 |
| Z0RW | 1 | 5.20 | 4.59 | 0.49 |
| Z0RW | 2 | 6.62 | 6.55 | 0.81 |
| Z0RW | 3 | 3.37 | 3.29 | 0.72 |

Tableaux agrégés complets (moyenne et min–max, ablations et toutes les sondes, base et oracleReach) : `experiments/focus/stop_diag/tables.md`.
