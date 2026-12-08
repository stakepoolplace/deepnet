# PROTOCOLE V21 — PROJ-01 : projections conceptuelles multidimensionnelles — 2026-12-07
Directive « V21 — Première validation expérimentale de HCMT et reprise de l'apprentissage compositionnel », §8.

**Statut : non gelé, aucune exécution confirmatoire.** Résultats du pilote : §7 et `proj01/pilot_summary.txt`.
- Contrôles techniques : 94/94 (`proj01/selftest-proj01.txt`).
- Pilote de faisabilité réalisé sur les mondes 1–2, graines 1–2 (§7). Ces mondes et graines deviennent **diagnostiques** et sont exclus de la confirmation.
- Code : `fr.rcrn.icl.ProjWorld`, `fr.rcrn.icl.ProjNet`, `fr.rcrn.icl.ProjWorldTest`, compilés dans `/tmp/icl-rel67`.
- ProjNet ne dépend pas de `Hcmt`. Le module CPROJ est une copie de `Hcmt.ContextProj` dotée de crochets d'intervention.

## 1. Question
Une même entité peut-elle être rapprochée d'entités **différentes selon le contexte** ? Il faut le faire :
- sans que les dimensions pertinentes soient programmées ;
- sans effacer l'identité de l'entité ;
- en généralisant à des associations (propriété, sonde) et à un contexte composé jamais vus ?

Comparaison à nombre de paramètres apparié :
- un **embedding unique** ;
- un **conditionnement générique** (concaténation et MLP) ;
- une **attention multi-têtes classique** ;
- des **projections contextuelles apprises** (mélange à porte de M projections, comme dans HCMT).

## 2. Instrument `ProjWorld`
- **Graine de monde.** Elle fixe :
  - l'assignation des 27 entités aux triplets de valeurs ;
  - la permutation des valeurs de chaque propriété ;
  - les jetons anonymes des entités et des propriétés ;
  - les paires retenues.
- **Graine d'initialisation.** Elle fixe les paramètres et le flux d'entraînement.
- **Entités.** 27 = 3³, plan factoriel complet. K = 3 propriétés indépendantes (par exemple fonctionnelle, structurelle, positionnelle), chacune à V = 3 valeurs. **Les valeurs ne sont jamais fournies au modèle.**
- **Contexte.** Un ensemble de jetons de propriété anonymes. Il désigne les propriétés selon lesquelles deux entités doivent être « semblables ».
- **Épisode.** `[jetons de contexte] sonde SEP c1 … cN Q`. La réponse est l'indice du **seul** candidat qui partage avec la sonde les valeurs de **toutes** les propriétés du contexte. N = 4.
- **Contraintes anti-raccourci**, vérifiées sur 3 000 épisodes par split et par monde :
  1. Un distracteur a un recouvrement global (toutes propriétés) au moins égal à celui de la réponse.
  2. Un distracteur partage avec la sonde une propriété hors contexte.
  3. Contexte composé : chaque propriété du contexte est partagée par un distracteur.

**Splits**

| Split | Contenu |
|---|---|
| TRAIN / VAL | contextes {0}, {1}, {2}, {0,1}, {0,2} ; aucune propriété du contexte n'est retenue pour la sonde |
| TEST_PAIR | **associations inédites** : contexte simple k et sonde p dont la paire (k, p) est retenue. 4 sondes par propriété, chaque valeur représentée. p n'a jamais été sonde dans un contexte contenant k, mais a été vue comme **candidate** dans ces contextes : la tâche est résoluble, contrôle « min ≥ 50 occurrences / 30 000 » |
| TEST_CTX | **contexte composé inédit** {1,2}, combinaison de jetons de propriété vus |
| TEST_N6 | 6 candidats au lieu de 4 |
| Paires contrefactuelles | même sonde, mêmes candidats, deux contextes simples, deux réponses différentes (VAL et TEST_PAIR) |

**Références**, sans modèle. Valeurs du monde 1 (`proj01/selftest-proj01.txt`, mondes 0–3 semblables) :

| Split | oracle | contexte seul | identité seule (recouvrement maximal) | une propriété quelconque | meilleure propriété fixe |
|---|---|---|---|---|---|
| VAL | 1,00 | 0,25 | 0,37 | 0,34 | 0,42 (propriété 0, présente dans 3/5 contextes) |
| TEST_PAIR | 1,00 | 0,26 | 0,32 | 0,37 | 0,40 |
| TEST_CTX | 1,00 | 0,26 | 0,47 | 0,28 | **0,48** (une seule des deux propriétés) |
| TEST_N6 | 1,00 | 0,17 | 0,34 | 0,25 | 0,40 |

La meilleure référence non contextuelle reste ≤ 0,50 sur tous les splits et tous les mondes testés.

## 3. Modèles (`ProjNet`)
D = 64, lot de 32, Adam lr 1e-3, montée sur 100 mises à jour, écrêtage 1,0. Paramètres : CPROJ 35 336, CONCAT 35 308, MHA 38 033, EMB 2 048, CPROJ_PRIV 14 336.

| Modèle | Vue v(e, C) | Score |
|---|---|---|
| **EMB** | identité lnc(e) | ⟨v_p, v_ci⟩/(Dτ) ; **plancher structurel**, le contexte n'est pas utilisé |
| **CONCAT** | lnc(MLP([e ; Σ jetons de C])), largeur appariée | idem |
| **MHA** | Transformer causal, 2 blocs, 4 têtes, sans position, avec plongements de rôle, largeur appariée ; vue = sortie à la position de la sonde dans [C] e | pointeur sur les sorties des candidats |
| **CPROJ** | lnc(Σ_m α_m(C)·e·W_m), M = 8, α = softmax(G·Σ jetons de C) | ⟨v_p, v_ci⟩/(Dτ) |
| **CPROJ_PRIV** (privilégié) | M = K = 3, α fixé à l'indicatrice des propriétés de C : **dimensions programmées** | idem |

Asymétrie déclarée :
- Les modèles à vues (EMB, CONCAT, CPROJ) imposent un score **symétrique** sonde/candidat. C'est un a priori favorable à TEST_PAIR, car une entité vue comme candidate l'est aussi comme sonde.
- MHA ne l'impose pas.
- Le contraste CPROJ − CONCAT isole donc le **mécanisme de projection à porte** à structure de score égale. Le contraste CPROJ − MHA compare deux familles d'architectures.

## 4. Mesures
1. **Exactitude** par split et par contexte : contextes vus simples et composés, TEST_PAIR par propriété, TEST_CTX, TEST_N6.
2. **Cohérence contrefactuelle** : les deux membres de la paire sont corrects.
3. **Transplantation du contexte** : le contexte de b est imposé à l'épisode a, et on mesure la part des réponses qui suivent b. Cela vaut pour tous les modèles. EMB y est insensible par construction.
4. **Sélectivité contextuelle des vues** : Sel_P(vues_C) = cos moyen (même valeur sur P) − cos moyen (valeurs différentes).
   - On rapporte la matrice contexte × propriété.
   - Synthèse **dSel** = moyenne sur k de Sel_k(vues_{k}) − Sel_k(vues_{k′≠k}) : le changement de contexte modifie-t-il les relations de similarité pertinentes ?
5. **Conservation de l'identité** :
   - **Identité inter-contextes** : part des entités dont la vue dans C1 a pour plus proche voisin leur propre vue dans C2. Hasard 1/27 = 0,037.
   - Part des vues distinctes dans un même contexte.
6. **Interventions**, CPROJ et CPROJ_PRIV :
   - α forcé sur une projection m : sélectivité par propriété (spécialisation des projections) ;
   - neutralisation de la projection m : exactitude par contexte simple (dépendance fonctionnelle) ;
   - α par contexte, y compris pour le contexte inédit {1,2}.

## 5. Critères proposés pour la confirmation (à geler avant toute exécution confirmatoire)
Révisions faites **à partir du pilote**, avant tout gel ; elles sont justifiées en §7.
- Ajout d'une référence apprise non contextuelle : **EMB**.
- Budget fixé à 3 000.
- P5 redéfini : le critère absolu d'identité de 0,80 n'est pas atteignable, même par la référence privilégiée.

**Plan de confirmation**
- 5 modèles × 3 mondes (3, 4, 5 ; jamais utilisés) × 3 graines (101–103), soit 45 exécutions.
- Budget fixe **B = 3 000** mises à jour, sans arrêt anticipé.
  - La maîtrise VAL est atteinte en ≤ 1 000 mises à jour dans 12/12 exécutions autonomes du pilote. Les mesures TEST_CTX de CPROJ progressent jusqu'à 2 000–3 000.
  - Coût estimé : environ 2 h 30 mural avec 2 processus.

**Références de marge**, pour chaque split : R* = max(meilleure référence non contextuelle du §2 ; exactitude d'EMB dans la même exécution appariée, monde et graine).

**Porte d'évaluabilité E0**
- CPROJ_PRIV ≥ 0,95 sur VAL, TEST_PAIR et TEST_CTX dans ≥ 8/9 exécutions : l'instrument est résoluble avec les bonnes dimensions.
- Au moins un modèle autonome atteint VAL ≥ 0,90 dans ≥ 7/9 exécutions.
- Sinon : **non évaluable**, sans verdict architectural.

**Propriétés.** Critères par modèle. « ≥ 7/9 » signifie au moins 7 exécutions sur 9, avec au moins 2 sur 3 dans chaque monde.

| Propriété | Seuils | Échelle |
|---|---|---|
| **P1, similarité contextuelle apprise** | VAL ≥ 0,90 et ≥ R* + 0,20 | ≥ 7/9 |
| **P2, associations inédites** | TEST_PAIR ≥ 0,85 et ≥ R* + 0,20 | ≥ 7/9 |
| **P3, contexte composé inédit** | TEST_CTX ≥ 0,70 | ≥ 7/9 |
| **P4, cohérence contrefactuelle** | ≥ 0,80 en VAL et ≥ 0,70 en TEST_PAIR | ≥ 7/9 |
| **P5, contexte sans effacement de l'identité** | dSel ≥ 0,20 **et** identité inter-contextes ≥ 0,30 (≥ 8 × hasard) | ≥ 7/9 |

- P3 : le seuil de 0,70 vaut 0,48 + 0,20, arrondi. EMB est à ≤ 0,05 sur ce split.
- P5 : l'identité inter-contextes est rapportée à côté de celle de CPROJ_PRIV, la référence privilégiée, qui atteint 0,45–0,47.
- **P5 modèle par modèle** :
  - pour EMB et CPROJ, l'identité est en outre **conservée par construction** dans la table d'identité, que le contexte ne modifie pas ;
  - pour CONCAT et MHA, seule la vue existe.
  - On distingue « identité conservée dans la représentation » (structure) et « identité récupérable depuis la vue contextuelle » (mesure).

**Contrastes principaux**, par paires (même monde, même graine), sur les 9 paires :
- **C-B (principal)** : CPROJ − CONCAT sur TEST_CTX. Le pilote montre un écart moyen de +0,19, de signe constant 4/4.
- **C-C** : CPROJ − MHA sur TEST_PAIR et TEST_CTX. Pilote : +0,61 et +0,56.
- **C-A** : CPROJ − EMB sur VAL. C'est un contrôle de l'apport du contexte.
- Un avantage est retenu si la différence moyenne est ≥ 0,10 et de même signe dans ≥ 7/9 paires.
- Une absence de différence n'est **pas** une équivalence.

**Descriptif** (non décisif) :
- spécialisation des projections : sélectivité sous α forcé ; neutralisation, avec une projection dont le retrait fait chuter un seul contexte simple d'au moins 0,20 en laissant les autres à ≥ 0,95 ;
- α sur le contexte inédit ;
- transplantation du contexte.

**Arrêt.** Si E0 n'est pas franchi, ou si CONCAT et MHA atteignent P1–P4 comme CPROJ, l'instrument ne départage pas les architectures. On le déclare non discriminant **sans multiplier les variantes**. La seule extension prévue est un monde plus grand (K = 4, contextes composés de 3 propriétés, à préenregistrer séparément).

## 6. Limites déclarées
- Le monde est petit : 27 entités et 3 propriétés. Une table d'identité suffit à mémoriser les valeurs.
- Le contexte est fourni par des jetons dédiés. Il n'est pas inféré de la situation.
- Les propriétés sont catégorielles et équilibrées.
- La symétrie du score des modèles à vues est un a priori (§3).
- CPROJ_PRIV programme les dimensions : c'est une référence, pas une condition autonome.
- PROJ-01 est indépendant de HCMT-01. Un résultat positif justifierait d'activer `ctxProj` (H6) dans HCMT, sans le valider dans HCMT.

## 7. Pilote de faisabilité (2026-12-07 ; diagnostique, exploratoire)
**Plan** : 5 modèles × mondes 1–2 × graines 1–2, soit 20 exécutions. 3 000 mises à jour, évaluation toutes les 500, 2 processus. Environ 30 min mural ; 1 à 7 min par exécution (MHA la plus lente).
- Journaux : `proj01/pilot/P_<modèle>_w<monde>_s<graine>.log`. Synthèse : `proj01/pilot_summary.txt`.
- Mondes 1–2 et graines 1–2 sont désormais diagnostiques.

**Résultats à 3 000 mises à jour** (intervalles sur les 4 exécutions de chaque modèle)

| Modèle | VAL | TEST_PAIR | TEST_CTX | Cohérence cf. VAL / TEST_PAIR | dSel | Identité inter-contextes |
|---|---|---|---|---|---|---|
| EMB | 0,54–0,59 | 0,07–0,09 | 0,02–0,05 | 0 / 0 | 0 | 1,00 (vue = identité) |
| CONCAT | 1,00 | 1,00 | **0,41–0,80** | 1,00 / 1,00 | 1,13–1,15 | 0,39–0,44 |
| MHA | 0,98–1,00 | **0,31–0,55** | **0,34–0,47** | 0,98–1,00 / 0,34–0,51 | 0,12–0,22* | 0,37–0,46* |
| CPROJ | 1,00 | 1,00 | **0,91–1,00** | 1,00 / 1,00 | 1,09–1,11 | 0,39–0,42 |
| CPROJ_PRIV (privilégié) | 1,00 | 1,00 | 1,00 | 1,00 / 1,00 | 1,08–1,09 | 0,45–0,47 |

\* Pour MHA, la vue est la sortie à la position de la sonde dans [C] e. Ce n'est pas le calcul qu'il utilise pour répondre (les candidats attendent la sonde) : la sélectivité de ses vues est donc peu informative.

**Apprenabilité et évaluabilité**
- L'instrument est apprenable et évaluable.
- La porte E0 serait franchie : CPROJ_PRIV atteint 1,00 partout ; trois modèles autonomes maîtrisent VAL en ≤ 1 000 mises à jour.
- EMB, sans contexte, montre qu'une similarité apprise non contextuelle dépasse les références du §2 sur VAL (0,54–0,59, et 0,71–0,82 sur les contextes composés vus, car la propriété 0 est présente dans 3 contextes sur 5). Il tombe sous le hasard sur TEST_PAIR et TEST_CTX. D'où la marge R* qui inclut EMB.

**Discrimination**
- VAL ne départage pas : CONCAT, MHA et CPROJ sont à environ 1,00.
- **TEST_PAIR** sépare les modèles à score symétrique (CONCAT et CPROJ, 1,00) de MHA (0,31–0,55). C'est l'a priori structurel déclaré au §3.
- **TEST_CTX** sépare CPROJ (0,91–1,00) de CONCAT (0,41–0,80, très variable) et de MHA (0,34–0,47). C'est le contraste le plus informatif pour le mécanisme de projection à porte.

**Interventions sur CPROJ** (monde 1, graine 1)
- **Spécialisation** : avec α forcé, des projections deviennent sélectives d'une seule propriété (m4 → P0 0,68 ; m5 → P1 0,62 ; m1 → P2 0,55). Les autres sont mixtes ou faibles.
- **Dépendance fonctionnelle** : retirer m4 fait chuter le contexte {0} à 0,63 et laisse les autres à 1,00. Retirer m1 fait chuter {2} à 0,79 ; retirer m5 fait chuter {1} à 0,91.
- **Contexte inédit {1,2}** : α combine m1 (0,34), m6 (0,23) et m5 (0,15). La sélectivité conjointe des vues vaut 0,67 ; les vues sont sélectives de P1 (0,36) et de P2 (0,50).

**Points faibles révélés par le pilote**
- **Conservation de l'identité**. L'identité inter-contextes des vues reste à 0,39–0,47 pour tous les modèles contextuels, y compris la référence privilégiée, contre un hasard à 0,04. Les vues privilégient fortement la propriété du contexte (dSel ≈ 1,1).
  - Le critère initial de 0,80 n'était pas atteignable : il est remplacé (§5).
  - Pour CPROJ, l'identité est conservée dans la table d'identité, non modifiée par le contexte. Elle n'est que partiellement récupérable depuis la vue.
- **Facilité de l'instrument**. Le monde est petit et VAL sature. Les tests de généralisation départagent, mais CPROJ atteint presque la référence privilégiée.
  - Si la confirmation reproduit ce plafond, l'extension K = 4 (§5, arrêt) sera nécessaire pour tester la robustesse.
