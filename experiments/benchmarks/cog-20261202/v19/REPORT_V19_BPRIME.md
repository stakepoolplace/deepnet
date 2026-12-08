# Rapport V19 — B′ et ablations des prédispositions

Préenregistrement `PREREGISTRATION_V19_BPRIME.md` (hachages `freeze-v19-bprime.txt`) ; B′ : 200 graines (701–900), deux sous-expériences sur les mêmes développements W1 : **plain** (réplication) et **decoys** (leurres) ; ablations : 60 graines (601–660) ; sorties `dev01ppp/bp-plain-analysis.txt`, `bp-decoys-analysis.txt`, `abl-analysis.txt`. Verdicts antérieurs inchangés.

## Verdict
1. **Réplication (B′-plain) : les critères historiques B-P1…B-P5 ne sont satisfaits ni pour C1(V0) ni pour C1(Vs)** (B-P4 et B-P5 oui ; B-P1, B-P2, B-P3 non). Le bénéfice de **coût** se réplique ; le gain de **taux de maîtrise** reste non démontré.
2. **Hypothèse distincte « efficacité d'apprentissage » (H-eff) : satisfaite** pour C1(V0) et C1(Vs) contre B1 et contre Rand (RMST ≤ 0,7 × B1 / ≤ 0,8 × Rand avec non-infériorité du taux de maîtrise, marge −0,10). Elle ne modifie aucun verdict antérieur.
3. **Généralisation (B′-decoys) : échec net.** Avec des leurres, C1 et C1(Vs) sont **nettement pires que sans bibliothèque** (C1 − B1 = −0,285 [−0,360 ; −0,210] ; C1(Vs) − B1 = −0,320 [−0,395 ; −0,245]) ; fausse généralisation 1,00 ; couverture 0,00. Cause identifiée en diagnostic (non corrigée dans B′) : la règle de domaine « restreindre aux formes connues présentes » est piégée par un leurre de forme connue (le plot de W1, inerte en W2), qui écarte le vrai plot nouveau.
4. **Ablations** : forte dépendance aux **coordonnées relatives** ; dépendance partielle à la **préférence pour les entités inchangées** ; **pas de dépendance démontrée** à l'attribution par contact, à l'état initial canonique ni aux contextes de contrôlabilité pour l'acquisition.
5. **Composition/cascade** : non lancée (critères de réplication et de domaine non satisfaits).

## B′-plain (réplication, n = 200)
| Mesure | C1 (V0) | C1 (Vs) | B1 | B1b | Rand | P |
|---|---|---|---|---|---|---|
| Maîtrisé (fraction) | 0,755 | 0,795 | 0,715 | 0,690 | 0,745 | 1,000 |
| Coût médian | 574 | 570 | 2 509 | 2 586 | 2 580 | 568 |
| RMST (8 000) | 2 693 | 2 247 | 3 928 | 4 227 | 3 972 | 566 |
| Proportion à 1 000 interactions | 0,63 | 0,71 | 0,00 | 0,005 | 0,00 | 1,00 |
| Allumage acquis en W1 | 0,695 | 0,825 | | | | |
- C1(V0) − B1 = +0,040 [−0,045 ; +0,125], RMST 0,69 ; C1(Vs) − B1 = +0,080 [−0,005 ; +0,165], RMST 0,57 ; C1(Vs) − Rand = +0,050 [−0,030 ; +0,130], RMST 0,57. Bruit de mesure : B1b − B1 = −0,025 [−0,110 ; +0,060].
- Conditionnel (compétence d'allumage acquise) : C1(V0) +0,094 [0,000 ; 0,187] (n = 139) ; **C1(Vs) +0,176 [0,091 ; 0,261]** (n = 165) : IC > 0 mais sous le seuil de +0,20.
- **Interaction simplification × réutilisation** = +0,040 [−0,030 ; +0,110] : non distincte de zéro ; l'effet de Vs passe surtout par la **disponibilité** de la compétence (0,825 contre 0,695), pas par une meilleure réutilisation à disponibilité égale.
- Domaines (sans leurres) : fausse généralisation 0,00 ; couverture 0,72 (V0) et 0,84 (Vs) ; précision des formes du domaine 0,90 / 0,93.
- Coûts : acquisition en W1 + W2 contre W2 seul : médiane 2 271 contre 2 509 (V0), 2 150 contre 2 058 (Vs) ; rapport des moyennes 1,04 (V0) et 0,89 (Vs) ; **développement complet de 8 000 + W2 : 10 693 / 10 247 contre 3 928** pour B1 : la bibliothèque ne se rentabilise qu'après ≈ 5–6,5 transferts de ce type. Coût de calcul comparable (≈ 3 s).
- Compétences non pertinentes (Rand) : aucun effet négatif ni positif distinct de B1.

## B′-decoys (n = 200)
Maîtrisé : C1 0,090 ; C1(Vs) 0,055 ; B1 0,375 ; Rand 0,340 ; P 1,00 ; à 1 000 interactions : C1 0,04, B1 0,00. L'avantage de coût de C1 disparaît ; il y a **transfert négatif massif** causé par la bibliothèque. Domaines : un leurre figure dans le domaine appris dans 100 % des compétences d'allumage, le vrai plot dans 0 %. Ce n'est pas une généralisation réussie : c'est une **fausse généralisation par ressemblance d'apparence**.

## Ablations (60 graines ; développement W1 seulement)
| Ablation | REACH | Allumage utile (V0 / Vs) | Lecture |
|---|---|---|---|
| full (contrôle) | 1,00 | 0,383 / 0,500 | |
| abs_coords (coordonnées absolues) | **0,25** | 0,000 / 0,000 | dépendance **forte** (Δ −0,38 / −0,50) |
| nopref (cible au hasard) | 1,00 | 0,200 / 0,200 | dépendance **partielle** (Δ −0,18 [−0,33 ; −0,03] / −0,30 [−0,47 ; −0,13]) |
| no_contact | 1,00 | 0,383 / 0,467 | pas de dépendance démontrée (Δ −0,03 [−0,17 ; +0,10]) |
| random_start | 1,00 | 0,450 / 0,717 | pas de dépendance ; Vs **+0,217 [0,050 ; 0,383]** (hypothèse : diversité des départs, non testée) |
| ctx_action_only | 1,00 | 0,383 / 0,500 | n'affecte pas l'acquisition ; réduit le rappel de la détection de contrôlabilité (0,89 → 0,65) car la contrôlabilité n'est pas utilisée dans le comportement |
Lecture : l'architecture dépend d'une **représentation relative à soi** (P5) pour apprendre REACH ; la préférence pour les entités inchangées aide ; l'attribution par contact, jugée critique en pilotage (événements spontanés), n'a pas d'effet détectable avec ce monde et cet effectif — **ne pas la confondre avec une capacité d'apprentissage causal autonome** : la détection de contrôlabilité est évaluée mais n'alimente pas la décision.

## Limites
Monde jouet à un mécanisme ; le piège du domaine est une propriété de la règle de restriction du code (documentée) et non du principe de réutilisation ; les leurres sont deux (apparence connue/fonction différente ; fonction partiellement similaire) ; pas de compétences « non pertinentes » valides (Rand les approche) ; les ablations ne mesurent que l'acquisition en W1. Les graines 601–660 et 701–900 deviennent diagnostiques.
