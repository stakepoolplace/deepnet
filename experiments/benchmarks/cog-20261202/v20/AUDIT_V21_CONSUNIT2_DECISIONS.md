# V21 — CONS-UNIT2 v2 : audit des décisions de réorganisation (K2/K3)

**Statut : diagnostic post hoc déclaré.** Rien de ce qui suit n'est préenregistré. Le verdict du pilote (`REPORT_V21_CONSUNIT2_PILOT.md` : négatif pour la réorganisation implémentée) **est conservé tel quel**. Le gel (`consunit2/v2/freeze-consunit2v2.txt`, Seg10.java sha256 d9729900…) n'a pas été modifié. Les verdicts antérieurs (CONS-UNIT « non informatif », Seg05–Seg08) sont intacts.

Date : 2026-12-07. Calcul local, au plus 2 processus java simultanés, sans changement de priorité, sans PC distant.

## 1. Objet

Identifier, sur les exécutions existantes du pilote (lexiques 43/47/53 × initialisations 1/2), les décisions incorrectes du mécanisme de détection/révision. L'analyse sépare deux échecs :

- **(a) Proposition** : l'opération correcte figure-t-elle parmi les candidates ?
- **(b) Reconnaissance** : injectée parmi les candidates (oracle de proposition), est-elle retenue ? Appliquée directement, le critère la juge-t-il meilleure ?

## 2. Méthode

- **Rejeu déterministe.** Mêmes constructions et mêmes graines que `Seg10.run` :
  - `Seg08.build(init, lex, 3000, 60)` ;
  - monde `World(W, lex·11+init)` ;
  - détection `Random(lex·1000+init·10+k)` sur 150 flux ;
  - révision `revise(seed=lex·1000+init·10+k)` ;
  - adaptation `Random(init·7+lex+99)`.

  Copies instrumentées de `detect`/`revise` (`Seg10Audit`), sans modification de Seg10.
- **Reproduction vérifiée.**
  - Détection et résumé de révision de la ronde 1 identiques à Seg10 gelé : 6/6.
  - Résumés des rondes 1–3 identiques aux journaux du pilote, pour K2 et K3 au budget 300.
  - Exactitudes finales à B = 300 identiques au pilote : 12/12.
- **Périmètre temporel.**
  - La ronde 1 est commune à K2/K3 et aux trois budgets, car rien n'est adapté avant la première révision. C'est le point de décision principal.
  - Les rondes 2–3 sont rejouées au budget 300 (100 mises à jour par ronde, comme le pilote).
  - Aucune nouvelle campagne d'entraînement. Seules des adaptations courtes (100 mises à jour) ont servi aux tests d'oracle.
- **Vérité, utilisée seulement pour l'évaluation.**
  - Inventaire de W″, plus les paires de contexte de la bibliothèque oracle.
  - **Cohérence symbolique d'une occurrence** : l'effet isolé du segment, appliqué à l'état précédent, égale l'effet observé dans le flux.
  - **Unité incohérente** : cohérence < 0,95 sur ≥ 3 occurrences.
  - **Usage « sans événement »** : occurrences dans 200 flux sans événement injecté.
- **Fichiers.**
  - Classes : `src/main/java/fr/rcrn/icl/Seg10Audit.java`, `Seg10Audit2.java`, `Seg10Audit3.java` (nouvelles, diagnostiques).
  - Journaux : `consunit2/v2/audit/audit_lex*_i*.log`, `audit2_*.log`, `audit3_*.log`.
  - Agrégation : `analyse_audit.py` → `analyse_audit.txt`.

## 3. Décisions incorrectes

### 3.1 Unités valides abandonnées

En ronde 1, **21 unités valides sur 78 actives sont abandonnées.** Dans 18 de ces cas, l'unité est utilisée dans des flux sans événement :

| Catégorie | Gardées | Abandonnées |
|---|---|---|
| Motifs non affectés (STABLE) | 35 | 0 |
| Composants d'idiome (valides hors idiome) | 16 | 8 |
| Unités contextuelles (valides en classe 0) | 6 | 10 |
| Idiome / paire de contexte déjà présents | 0 | 3 |

Effet immédiat, sans adaptation : l'exactitude sur les flux sans événement passe de **1,00 à 0,48–0,89** selon l'exécution (43-1 0,55 ; 43-2 0,48 ; 47-1 0,53 ; 47-2 0,76 ; 53-1 0,64 ; 53-2 0,89). L'effondrement de la catégorie « aucun » rapporté par le pilote est donc produit par la révision elle-même.

**Pourquoi l'utilité est négative.** Décomposition exacte de l'utilité d'abandon, en sommes sur les 29 unités valides signalées :

| Composante | Contribution |
|---|---|
| Flux sans événement | **+3,15** (l'unité y est nécessaire) |
| Flux avec événement, occurrences cohérentes | −0,50 |
| Flux avec événement, occurrences incohérentes | **−5,51** |

Trois facteurs l'expliquent :

- **Perte dominée par les événements.** La perte de validation vaut ≈ 0 sur les flux sans événement et 4,0–5,5 sur les flux avec événement. Ces derniers forment 67–76 % du jeu de validation.
- **Retirer une unité baisse mécaniquement cette perte.** Le retrait remplace une prédiction confiante et fausse par un repli en lettres moins confiant. L'utilité mesure donc la **confiance erronée** dans les contextes où l'unité échoue, pas sa **nécessité** là où elle est correcte.
- **La décision est binaire.** Une unité correcte en classe 0 mais fausse en classe 1/2, ou correcte hors idiome mais fausse dans l'idiome, est abandonnée entièrement. Une restriction de domaine ou une fusion aurait été la bonne opération.

Même les motifs non affectés ont une contribution négative sur les flux à événement (−3,03 sur 35 unités) : 21 des 48 unités valides et cohérentes ont une utilité ≤ 0. Elles ne sont protégées que parce que seules les unités signalées sont soumises à l'abandon.

**Unités nouvelles et correctes.** Les paires de contexte et idiomes déjà présents dans la bibliothèque (3 cas) ont une cohérence de 1,00, mais une exactitude de modèle de 0 : leur représentation n'a pas été réapprise. Ils sont signalés (taux d'erreur 1,00) puis abandonnés (utilité −0,02 à −0,05).

### 3.2 Unités incorrectes conservées

- **Incohérentes (35 au total) : 17 conservées en ronde 1.**
  - 9 ont été signalées, puis conservées avec subdivision et révision de domaine. Pour les unités contextuelles, la restriction de domaine est l'action pertinente, mais les fragments créés sont surtout incohérents (§ 3.5).
  - 8 n'ont pas été signalées. Ce sont soit des taux d'erreur sous le seuil de 25 %, soit des concaténations rares.
- **Hors inventaire W″ : 63 gardées, 22 abandonnées.** Beaucoup sont des concaténations cohérentes et sans danger. L'utilité ne les sépare pas des unités valides (AUC 0,47, voir § 3.6).

### 3.3 Attribution des erreurs (détection)

Unités signalées en ronde 1 : 58 au total (6 exécutions), dont 25 par la règle des lacunes. Cause dominante des erreurs, d'après la vérité :

| Cause dominante | Unités |
|---|---|
| Dépendance au contexte | 15 |
| Idiome | 10 |
| Représentation seule (segment cohérent, modèle faux) | 9 |
| Aucune erreur observée (signalement par bord commun avec une lacune) | 24 |

Unités structurellement fausses (incohérentes ou hors inventaire) non signalées : 6 à 14 par exécution.

Le signal de détection est une **erreur du modèle** : AUC 0,91 contre « mal prédite », mais 0,77 seulement contre « incohérente ». Une même réponse (abandon si l'utilité est ≤ 0, subdivision si l'unité est incohérente) s'applique quelle que soit la cause. Les erreurs de représentation et les erreurs de structure ne sont pas distinguées. Le test de cohérence traite la dépendance au contexte comme une erreur de segmentation.

### 3.4 Fusions nécessaires non proposées

Fusions nécessaires : idiomes c1·c2, et paires (motif précédent de classe ≠ 0)·(motif contextuel).

- **Après l'abandon, ordre gelé.** Observations cumulées sur les rondes 1–3 et K2/K3 :

  | Type | Observations | Absentes (composant abandonné) | Absentes (composants actifs) | Candidates non fusionnées | Fusionnées |
  |---|---|---|---|---|---|
  | Idiomes | 72 | 49 | 10 | 13 (rang/plafond ou existante 7, restriction 6) | 0 |
  | Paires de contexte | 354 | 222 | 85 | 43 (compte < 5 : 33 ; rang 6 ; restriction 4) | 4 |

- **Avant l'abandon, mêmes 300 flux (`Seg10Audit2`).**
  - Idiomes : la paire aurait été retenue (compte ≥ 5, rang ≤ 8 parmi les éligibles) dans **10/12** cas.
  - Paires de contexte : **43/59 ont un compte < 5** en 300 flux, car la combinaison d'un motif précédent et d'un motif contextuel est rare. Seules 12/59 auraient été retenues.
- **Défaut d'implémentation découvert (`Seg10Audit3`).** **9/12 concaténations d'idiomes et 14/59 paires de contexte existent déjà, inactives**, dans la bibliothèque de base : elles ont été créées puis abandonnées pendant la construction, dans l'ancien monde. L'étape de fusion de `revise` les ignore (`idx.containsKey`) **sans les réactiver**, alors que la subdivision réactive (`keep`). Dans la révision contrefactuelle sans abandon, seuls les deux idiomes non indexés sont créés.
- **Pouvoir discriminant du critère de fréquence.** AUC 0,72 en ronde 1 (médiane), mais le top 8 des fusions éligibles avant abandon contient 24 concaténations hors inventaire sur 46.

### 3.5 Subdivisions nécessaires non proposées

- **Type a (cA → N1, N2).**
  - Le parent est **abandonné avant l'étape de subdivision** dans 12/14 observations.
  - Même subdivisé, il ne fournirait que N1. **N2 = cA[2:] + lettre nouvelle n'est engendrable par aucune subdivision** : la proposition est impossible par construction.
- **Type b (cB → B1, B2).**
  - Le parent reste **cohérent dans 54/54 observations** (incohérence 0/n), car B1∘B2 = ancien effet. Le besoin de subdivision n'apparaît que comme des lacunes en lettres (B1 ou B2 isolés).
  - La règle des lacunes signale bien le parent (30/54), mais le déclencheur de subdivision exige l'incohérence du parent et ne s'active jamais.
  - S'il s'activait, les moitiés au milieu seraient **exactement B1 et B2**. La génération des candidates est correcte ; c'est le déclencheur qui est mal conçu.
- **Subdivisions réellement produites** (révision sans abandon : 3–4 par exécution). Elles portent sur des composants d'idiome et des unités contextuelles. Les fragments créés sont majoritairement incohérents : [5,3] 0,00, [8,3,9,1] 0,00, [1,2] 0,03, [7,6] 0,00, etc. L'opération est la mauvaise pour la cause (contexte/idiome traités comme une erreur de frontière).
- **AUC du score d'incohérence contre « parent à subdiviser » : 0,40** (médiane, rondes 1–3). Le score est anti-aligné avec le besoin.

### 3.6 Pouvoir discriminant des critères (synthèse)

| Critère | Cible | AUC |
|---|---|---|
| Détection (taux d'erreur) | mal prédite par le modèle | 0,91 (poolé, ronde 1) |
| Détection (taux d'erreur) | incohérente | 0,77 (poolé) ; médianes par exécution 0,69 / 0,68 / 0,65 (rondes 1/2/3) |
| −utilité | incohérente | 0,62 (poolé, ronde 1) ; 0,70 parmi les signalées |
| −utilité | hors inventaire W″ | 0,47 (poolé, ronde 1) ; médiane 0,45 [0,23 ; 0,73] en ronde 1, puis 0,87 et 0,84 (après l'abandon massif) |
| Incohérence (subdivision) | parent a/b | 0,40 |
| Fréquence de paire (fusion) | paire nécessaire | 0,72 (ronde 1, n = 8 exécutions × conditions ayant des positifs) |

## 4. Séparation (a) proposition / (b) reconnaissance

### 4.1 Opération correcte appliquée directement (ronde 1, sans le mécanisme)

Moyennes sur 6 exécutions. Δ = avec l'opération − sans l'opération.

| Opération | Δperte val. immédiate | Δperte val. après 100 maj. | Unités ajoutées d'utilité ≤ 0 (immédiat → 100 maj.) | Δexactitude du type après 100 maj. |
|---|---|---|---|---|
| a : N1, N2 (parent retiré) | −0,24 | −0,05 | 5/12 → 0/12 | +0,24 (6/6 > 0) |
| b : B1, B2 (parent retiré) | **+0,42** | **+0,02** | 7/12 → 0/12 | +0,16 (6/6) |
| c : F0 | −0,17 | −0,05 | 1/6 → 0/6 | +0,15 (6/6) |
| c : F1 | −0,08 | +0,00 | 1/6 → 0/6 | +0,09 (5/6) |
| d : paires de contexte | −0,26 | −0,12 | **51/83 → 36/83** | +0,55 (6/6) |

L'opération correcte améliore toujours le type visé, mais le critère global la reconnaît mal :

- Pour b, la perte de validation est pire immédiatement et non meilleure après adaptation, car le gain est dilué dans le mélange.
- Les nouvelles unités ont une utilité ≤ 0 avant d'avoir une représentation apprise.
- 43 % des paires de contexte restent d'utilité ≤ 0 même après 100 mises à jour.

### 4.2 Oracle de proposition sous le mécanisme

Les unités correctes (N1, N2, B1, B2, F0, F1, paires de contexte) sont injectées comme candidates créées au départ, puis le mécanisme gelé tourne sans changement sur 3 rondes au budget 300.

| Condition (B = 300) | a | b | c | d | aucun | Injectées survivantes |
|---|---|---|---|---|---|---|
| K3 (pilote, rejoué) | 0,41 | 0,49 | 0,61 | 0,31 | 0,64 | — |
| **K3 + injection** | **0,85** | **0,73** | **0,97** | **0,89** | **0,99** | 99/119 |
| K2 (pilote, rejoué) | 0,17 | 0,33 | 0,18 | 0,21 | 0,53 | — |
| K2 + injection | 0,61 | 0,46 | 0,93 | 0,80 | 0,97 | 92/119 |
| K0 (pilote) | 0,58 | 0,65 | 0,78 | 0,46 | 0,92 | — |
| K4 (pilote) | 0,99 | 0,99 | 1,00 | 0,96 | 1,00 | — |

- **K3 + injection contre K0, écart ≥ +0,05** : a 5/6, b 3/6, c 6/6, d 6/6. L'écart à K4 subsiste, surtout sur a et b.
- **Unités injectées abandonnées sous K3** : nouvelles N/B **15/24 (62 %)**, paires de contexte 5/83, idiomes 1/12. Tous ces abandons ont lieu **en ronde 1, avant toute adaptation** : l'unité est signalée (représentation non apprise) et son utilité est ≤ 0.
- **Réserve.** L'injection modifie aussi le découpage et protège des unités valides : les abandons de ronde 1 passent de 7,2 à 4,3 en moyenne. Ce test mesure donc conjointement la proposition et cette protection. Ce n'est pas un test pur de la sélection.

### 4.3 Bilan par type

| Type | (a) Proposition | (b) Reconnaissance |
|---|---|---|
| a (invalidation) | **Échec structurel** : N2 n'est pas engendrable ; le parent est abandonné avant d'être subdivisé. | **Échec** : N1/N2 injectées sont rejetées en ronde 1 (représentation non apprise). Appliquée et adaptée, l'opération est jugée meilleure. |
| b (subdivision) | **Échec du déclencheur** : le parent est cohérent. Les candidates seraient correctes. | **Échec** : perte pire immédiatement, à peine meilleure après adaptation ; B1/B2 injectées souvent rejetées. |
| c (idiomes) | **Échec principal** : abandon du composant avant la fusion, et doublons inactifs non réactivés. | **Plutôt réussie** : utilité > 0 immédiatement (10/12), injectés survivants 11/12. |
| d (contexte) | **Échec principal** : rareté sous le seuil de fréquence (43/59) ; mauvaise opération (subdivision plutôt que paire/domaine). | **Partielle** : 36/83 d'utilité ≤ 0 après adaptation. Les paires survivent sous le mécanisme surtout parce qu'elles ne sont pas signalées. |

Transversalement, **le critère d'abandon est la décision la plus destructrice**. Ponctuel, immédiat, global et dominé par les flux à événement, il :

- retire des unités nécessaires ailleurs (21 en ronde 1) ;
- supprime les composants dont dépendent les fusions nécessaires ;
- élimine les unités nouvelles correctes avant que leur représentation soit apprise.

Avec l'opérateur figé (K2), l'adaptation ne peut pas compenser ces erreurs.

## 5. Interprétation et limites

- **Diagnostic post hoc** sur 6 exécutions (3 lexiques × 2 initialisations), qui ont aussi servi au pilote. Aucun de ces lexiques n'est plus confirmatoire pour cette question.
- **Ces résultats expliquent le verdict négatif sans le modifier.** Ils ne montrent pas qu'une version corrigée réussirait. Les correctifs suggérés ci-dessous ne sont **pas** des résultats.
  - Période de grâce avant évaluation d'une unité.
  - Utilité mesurée par contexte, avec restriction de domaine plutôt qu'abandon.
  - Déclenchement des subdivisions par les lacunes.
  - Réactivation des doublons inactifs.
  - Proposition conditionnée au contexte pour les paires rares.
  - Attribution de la cause (représentation ou structure) avant l'opération.
- Le défaut de non-réactivation (§ 3.4) est un défaut de l'implémentation gelée (hérité de Seg09). Il est consigné ici et n'est pas corrigé dans Seg10.
- L'oracle de proposition (§ 4.2) est limité au budget 300 et confond proposition et protection des unités valides.
- La vérité « cohérence symbolique » est une approximation sur un nombre fini de flux.
- Le défaut d'analyse initial (colonnes de perte lues sur les mauvaises clés) a été corrigé avant la rédaction ; les journaux bruts ne sont pas affectés.

## 6. Décision

1. **Les grandes campagnes CONS-UNIT2 sont suspendues.**
   - Aucune extension du pilote, aucune variante de K2/K3, aucune campagne confirmatoire sur cet instrument avec le mécanisme actuel.
   - Conformément à la directive (« ne multiplie pas les variantes »), aucune version corrigée de `revise` n'est lancée.
2. **L'instrument est conservé**, en vue d'une future expérience de réorganisation dans HCMT :
   - `Seg10.java` (gelé, sha256 d9729900b1914bfa0cd4cce57ae563b5533ef3c71015096fddfc37ef74ce700d), `Seg10Test.java`, `consunit2/v2/CRITERES_VALIDITE.md`, `PREREGISTRATION_V21_CONSUNIT2_V2.md`, scripts d'analyse ;
   - lexiques **31/37/41** : diagnostiques (validité de l'instrument) ;
   - lexiques **43/47/53** : utilisés (pilote et présent audit), donc non réutilisables comme confirmation ;
   - toute expérience future exigera de nouveaux lexiques et un nouveau préenregistrement ;
   - classes `Seg10Audit*`, conservées comme outils de diagnostic.
3. Le verdict négatif du pilote, le gel et les verdicts antérieurs restent inchangés.
