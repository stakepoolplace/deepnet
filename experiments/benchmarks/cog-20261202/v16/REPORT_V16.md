# Rapport v16 — architecture de contrôle métacognitif (2 décembre 2026)

Données : `results.jsonl` (1 120 parties Key : 80 paires environnement×graine × 14 conditions), `g/results.jsonl` (420 parties, 35 environnements hors Key, 105 paires × 4 conditions). Scripts préenregistrés non modifiés : `analyze.py`, `analyze_g.py` (sorties : `analyze-output.txt`, `g/analyze-output.txt`). Classes figées `classes-v16` (sha256 dans `addendum-freeze.md`). Aucun seuil modifié après les mesures.

## 1. Résultats préenregistrés

Coût censuré moyen par niveau (actions ; niveau non résolu = budget restant), résolution :

| Condition | Coût | Résolution | | Condition | Coût | Résolution |
|---|---|---|---|---|---|---|
| A (v9) | 127,1 | 0,995 | | X011 | 109,1 | 1,000 |
| X000 | 282,4 | 0,633 | | X111 | 103,7 | 0,995 |
| X100 (R) | 100,8 | 1,000 | | X-oracle | 11,1 | 1,000 |
| X010 (F) | 157,4 | 0,978 | | BAN (interdit de réessayer) | 101,1 | 1,000 |
| X001 (M) | 112,3 | 1,000 | | W000 (mauvais a priori) | 309,4 | 0,645 |
| X110 | 98,2 | 1,000 | | W100 | 120,7 | 1,000 |
| X101 | 100,3 | 1,000 | | W111 | 118,6 | 1,000 |

| Hyp. | Résultat | Verdict |
|---|---|---|
| H1 effet principal R | 64,6 [52,8 ; 75,3], relatif 0,39 (seuil 0,25) | **confirmée** |
| H2 effet principal F | 31,9 [24,1 ; 40,0], relatif 0,21 (seuil 0,25) | **réfutée** |
| H3 effet principal M | 53,3 [44,8 ; 61,8], relatif 0,33 | **confirmée** |
| H4 X111 ≤ 0,85 × BAN | 103,7 contre 101,1, diff +2,5 [−7,7 ; 14,0] | **réfutée** |
| H5 résolution X111 ≥ 0,99 et ≥ A−0,01 | 0,995 (A : 0,995) | confirmée |
| H6 X111 ≤ 0,90 × A, IC < 0 | 103,7 contre 127,1, diff −23,4 [−38,7 ; −8,0] | confirmée |
| H7 fausses révisées ≥ 0,80, vraies préservées ≥ 0,50 et ≥ BAN+0,20 | fausses révisées 0,89 [0,84 ; 0,93] ; vraies préservées **non définie** | **réfutée** (critère non satisfait, voir §3) |
| H8 Brier X111 ≤ X000 − 0,05 et attribution ≥ 0,80 | 0,277 contre 0,798, diff −0,52 [−0,58 ; −0,47] ; attribution 269/278 = 0,968 | confirmée (réserve §3) |
| H9 W111 ≤ 0,70 × W000 | 118,6 contre 309,4 ; fausses révisées 0,98 | confirmée |
| H10 non-nuisance et bénéfice ≥ 2/4 groupes | non-nuisance 4/4 ; bénéfice 2/4 | confirmée (réserve §5) |
| H11 interactions | R×F 32,3 ; R×M 55,8 ; F×M 31,9 ; R×F×M 29,0 (IC tous > 0) | rapportées |
| V7 contrôle positif | X-oracle : résolution 1,000 | valide |

Contrôles de validité V1–V6 : réussis avant les runs (`validation/`). Aucun des critères d'échec « résolution en baisse avec coût en baisse » ou « dépendance à une information privilégiée » n'est déclenché.

## 2. Lecture centrale : le gain de v16 est l'interdiction de répéter

- Toute condition qui contient R (X100, X110, X101, X111) coûte 98–104, soit **le coût de BAN (101,1)**. H4 est réfutée : l'architecture complète n'est pas distinguable, en coût, de la règle arbitraire « ne jamais réessayer une paire échouée dans le niveau ».
- F n'ajoute rien une fois R présent (X100 100,8 ; X110 98,2). M n'ajoute rien non plus (X101 100,3 ; X111 103,7). Les effets principaux de F et M, et toutes les interactions, viennent du fait que X000/X010/X001 sont mal protégés contre la répétition, pas d'une complémentarité mesurée.
- Critère d'échec préenregistré « gain obtenu seulement par interdiction de répétition » : **atteint sur Key**.
- Ce que X111 fait de différent de BAN : 109 répétitions après échec, **toutes justifiées** (contexte différent), contre 0 pour BAN ; 38 expériences discriminantes ; 2 706 plans exécutés pour BAN contre 1 313 pour X111 ; plans qui ouvrent la porte 870/1 313 (66 %) contre 1 003/2 706 (37 %). X111 est donc plus économe en plans et plus précis, mais l'économie ne se traduit pas en actions : le coût restant est dominé par le balayage/test (avec X-oracle 11,1, la marge théorique reste énorme).
- Plans sur objets non pertinents : X111 1 007/1 972 (51 %) ; X000 27 697/35 896 (77 %) ; BAN 1 450/2 930 (49 %). Aucune condition n'identifie fiablement les objets non pertinents (HUD, case de main).

## 3. Réserves de mesure (à ne pas surinterpréter)

1. **H7, partie « vraies préservées »** : `trueBindingsWithFailure` vaut 0 dans toutes les conditions. Une paire vraie exécutée correctement n'échoue jamais : le générateur est déterministe, donc aucune relation vraie n'a jamais été « mal rejetée ». Le critère est indéfini par construction, la condition qu'il vise (détruire des connaissances correctes) n'est ni observée ni testable dans ces environnements. Verdict formel « réfutée » conservé conformément à la règle ; interprétation : **pas de preuve de préservation, pas de preuve de destruction**. Les environnements Key ne fournissent pas de faux échecs de relations vraies (pas de bruit, pas de dépendance d'état).
2. **Fausses révisées 0,89 (X111) contre 1,00 (BAN, par construction)** : la révision de X111 n'est pas supérieure à l'interdiction pure.
3. **Calibration (H8)** : le Brier baisse de 0,80 à 0,28, mais la confiance moyenne des plans faux (80,8 → 86,4) et vrais (80,5 → 85,3) évolue de façon quasi identique : **la confiance ne distingue pas les plans vrais des faux** et croît avec l'expérience. L'amélioration du Brier vient de la baisse générale du niveau de confiance et de la disparition des plans faux répétés, non d'une discrimination. Le critère d'échec « confiance non calibrée » est partiellement atteint (calibration globale oui, discrimination non). W111 : confiance plate (80,2 → 80,0), sans discrimination non plus.
4. **Attribution 0,968** : mesurée sur les plans où l'attribution a été tentée ; 116 plans ambigus de X111 ne comptent pas dans ce taux (ambiguïté explicite maintenue au lieu de trancher), ce qui est le comportement voulu mais pas une preuve de justesse.
5. Contrôle de mauvaises relations (W) : W111 récupère (118,6) mais il n'y a pas de condition « W + BAN » : on ignore si une règle arbitraire ferait autant.

## 4. Réponses aux 7 questions

1. **L'agent apprend-il de ses erreurs de raisonnement ?** Oui, au sens opérationnel : X000 répète 29 249 plans après échec (99 % des plans) ; X111 109, toutes justifiées. Mais l'effet est obtenu aussi par BAN ; la confiance dans les relations ne devient pas informative. Apprentissage = cessation de la répétition aveugle, pas amélioration des croyances.
2. **Distingue-t-il connaissance fausse et connaissance mal appliquée ?** Partiellement : le blâme est réparti lien/relation/ambigu (X111 : 143 / 19 / 116) avec 116 ambiguïtés explicites ; l'attribution à la relation est très rare (19), c'est-à-dire que l'agent blâme presque toujours l'instanciation, pas la relation. Cela est cohérent dans Key (relations apprises le plus souvent justes), non démontré là où la relation est fausse (W : X111 blâme 5 relations contre 4 528 ambiguïtés). La distinction n'est donc pas démontrée.
3. **Découvre-t-il des rôles fonctionnels ?** Non démontré. F ajoute 0 une fois R présent. Les plans sur objets non pertinents restent ~51 %. Le contrôle V4 (profils) a validé l'instrument, pas un gain décisionnel.
4. **Révise-t-il sans détruire les connaissances correctes ?** Indécidable ici (§3.1). Fausses liaisons révisées : 0,89 ; vraies : non mesurable.
5. **Compréhension ou réduction mécanique de la répétition ?** Principalement réduction mécanique : X111 ≈ BAN en coût sur Key (H4 réfutée). Le résidu non mécanique : économie de plans (−51 % exécutés), précision des plans (66 % contre 37 %), répétitions justifiées, expériences discriminantes — sans effet mesuré sur les actions.
6. **Généralisation à d'autres familles ?** Voir §5 : bénéfice sur Unlock2 et Switch+Arm, neutre sur Seq, nul sur Exch (aucune condition ne résout).
7. **Déficits d'acquisition restants.** (a) L'écart à l'oracle (103,7 contre 11,1) : l'agent ne sait pas construire de relations vraies à partir de l'observation seule ; (b) pas de discrimination de la confiance entre plans vrais et faux ; (c) aucune solution à EXCH (activation par état transitoire) ; (d) plans sur objets non pertinents ~51 % ; (e) blâme presque jamais attribué à la relation.

## 5. Généralisation (G, 105 paires, environnements non Key)

| Groupe | Coût A | Coût X111 | X111−A | Résolution A / X111 / BAN |
|---|---|---|---|---|
| Exch (n=24) | 375,0 | 375,0 | 0 | 0,000 / 0,113 / 0,021 |
| Seq (n=21) | 112,6 | 116,6 | +4,1 [−22,4 ; 35,6] | 1,000 / 0,990 / 0,971 |
| Unlock2 (n=24) | 198,1 | 166,0 | −32,0 [−61,2 ; −8,3] | 0,817 / 0,958 / 0,917 |
| Switch+Arm (n=36) | 350,7 | 298,8 | −51,9 [−76,1 ; −28,6] | 0,694 / 0,822 / 0,756 |
| Tous | 273,7 | 249,4 | −24,3 [−36,9 ; −12,3] | 0,625 / 0,725 / 0,668 |

- H10 confirmée selon les seuils (non-nuisance 4/4, bénéfice 2/4). **Réserves** : Switch+Arm utilise des familles déjà vues en développement (SWITCH, ARM) ; seule Unlock2 est un bénéfice sur famille de validation nouvelle. Exch et Seq (validation) n'apportent pas de bénéfice. Sur l'ensemble, X111 (249,4) fait mieux que BAN (265,8) et résolution 0,725 contre 0,668 (comparaison descriptive, pas de test préenregistré) : hors Key, l'architecture dépasse la simple interdiction, ce qui n'est pas le cas sur Key. Le jeu de test indépendant (TRANSPORT, CONTAIN, COUNTINH, INHIB) et les jeux ARC-AGI-3 réservés n'ont pas été touchés.
- Exch : coûts saturés à 375 (budget), aucune condition ne fait mieux ; résolution 11 % pour X111 : le défaut EXCH identifié en v12 (état transitoire du jeton) n'est pas résolu par la métacognition.

## 6. Limites

- Key dominé par un générateur déterministe sans bruit, sans faux échecs de relations vraies ; les capacités de « préservation » et d'attribution fine ne sont pas testées par l'environnement (§3.1).
- Le générateur ne contient pas d'environnements de transformation d'état, d'objets informatifs, ni de dépendances multiples hors des familles listées ; ces points demandés (i) restent non couverts.
- Les conditions diffèrent par des interventions codées à la main (règles de contraste, demi-défaite des échecs ambigus) : les tests META-01..13 prouvent leur **conformité logicielle**, pas une capacité émergente.
- Coût par niveau dominé par 5 niveaux × budget caché ; les écarts de 100 à 128 actions sont petits devant la marge à l'oracle.

## 7. Conclusion

Sur Key, une architecture métacognitive généraliste évite la dégradation catastrophique (X000 : 282 actions, 63 % de résolution) et récupère de mauvais a priori (W : 309 → 119), mais **son gain est équivalent à une interdiction arbitraire de réessayer** (H4 réfutée, F et M sans apport marginal, confiance non discriminante). Hors Key, elle dépasse A et BAN en moyenne (Unlock2, Switch+Arm), sans résoudre EXCH. Hypothèses : H1, H3, H5, H6, H8, H9, H10 confirmées ; H2, H4, H7 réfutées. La conclusion honnête : **v16 corrige la répétition, pas encore l'acquisition de connaissances causales justes** ; le prochain levier est la formation de relations vraies (écart à l'oracle de 10×) et un environnement qui exige préservation et révision (bruit, état transitoire).

Rien n'est commité, poussé ni fusionné ; la phase 5 n'est pas commencée.
