# REPORT V21 — ABS-01 pilote P1 (hiérarchie de concepts) — 2026-12-06
Protocole figé : `PREREGISTRATION_V21_ABS01.md` (`freeze-abs01.txt`), 8 conditions × 2 graines, 64 000 exemples, + unique extension préenregistrée à 128 000 pour H0 et H6n (IID ∈ [0,40 ; 0,90)). Journaux : `abs01/P1/`, `abs01/P1ext/` ; table : `python3 abs01/summarize_abs.py <dossier>`. Pilote exploratoire.

## 1. Verdict d'évaluabilité (critère figé : IID ≥ 0,90 dans les deux graines)
**Aucune condition n'est évaluable à 64 000 exemples** (IID 0,22–0,53). Après extension à 128 000 : H0 0,462 / 0,452 ; **H6n 0,715 / 0,678** ; aucune ≥ 0,90. Donc **aucune hypothèse H1–H6 n'est testée au sens confirmatoire** ; les différences entre conditions ci-dessous sont descriptives. Référence : le raccourci « sac de motifs » donne 0,694 (instrument, audit) ; H6n à 128k (0,68–0,72) est au niveau de ce raccourci, pas au-dessus, et l'ordre est ignoré par ce raccourci : la lecture des paires contrefactuelles (§4) est donc déterminante.

## 2. Tableau par condition, 64k (moyenne des 2 graines)
| Cond. | IID | COMP (combinaisons inédites) | LONG (productivité en longueur) | lettre suivante (niveau 0) | prédiction de concept top-1 (hasard 0,27) | identité fonctionnelle des variantes (même prédiction) |
|---|---|---|---|---|---|---|
| H0 plat | 0,419 | 0,139 | 0,177 | 0,669 | — | 0,68 |
| H1 fenêtres fixes | 0,411 | 0,169 | 0,164 | 0,673 | 0,15 | 0,79 |
| H2 regroupement aléatoire | 0,269 | 0,154 | 0,183 | 0,684 | 0,23 | 0,76 |
| H3 regroupement appris | 0,408 | 0,142 | 0,169 | 0,672 | 0,07 | 0,79 |
| H4 + prédiction conceptuelle | 0,439 | 0,333 | 0,169 | 0,683 | **0,95** | 0,80 |
| H5 + reconstruction | 0,400 | 0,214 | 0,163 | 0,679 | 0,92 | 0,79 |
| H6 frontières exactes + tout | 0,433 | 0,192 | 0,155 | 0,680 | 0,97 | 0,74 |
| H6n frontières exactes, sans L1/rec | 0,474 | 0,255 | 0,173 | 0,673 | 0,26 | 0,77 |

## 3. Séparation des six questions demandées
1. **Prédiction élémentaire (lettre suivante)** : 0,67–0,69 dans toutes les conditions (même niveau : l'encodage à codes sans préfixe en fixe une partie ; 0,36 seulement sur la première lettre d'un motif).
2. **Prédiction conceptuelle** : élevée seulement quand la perte InfoNCE est active (H4 0,95, H5 0,92, H6 0,97 ; hasard 0,27 ; H6n sans perte 0,26 = hasard). **La baisse de la perte contrastive n'est pas une preuve d'émergence de concepts** : H4–H6 prédisent le prochain concept parmi les segments de la séquence, mais cela ne s'accompagne d'aucun gain d'IID (0,40–0,44 vs 0,42 pour H0) et peut être obtenu par un raccourci de type empreinte de motif.
3. **Maîtrise de la transformation (réponse)** : non maîtrisée à 64k (IID ≤ 0,53) ; à 128k H6n atteint 0,68–0,72 ; par longueur (P2) la composition apprise ne dépasse pas K=2–3.
4. **Identité fonctionnelle des unités conceptuelles** : H6 : identification du motif par centroïde 0,95 (hasard 0,083) ; mais cosinus entre variantes **équivalentes** (même effet, surface différente) 0,14–0,18 contre 0,62 pour la même variante et 0,04 pour des motifs différents : les représentations de variantes fonctionnellement équivalentes sont proches de celles de motifs différents → **non interchangeables** (identité de surface, pas identité fonctionnelle) en H6 ; H6n à 128k : 0,65 vs 0,18–0,29 (meilleure séparation, mais la prédiction de variantes équivalentes ne dépasse 0,87–0,91 que pour une graine). Test de transplantation de concept : le donneur est suivi dans 0,26–0,36 des cas (inertie 0,19), neutralisation du concept modifie la prédiction dans 0,51–0,67 : usage causal partiel, non démontré comme composition.
5. **Généralisation compositionnelle (COMP)** : 0,12–0,43 ; le meilleur résultat (H6n 128k, 0,36–0,43) reste très inférieur à IID et hors seuil.
6. **Productivité sur séquences plus longues (LONG)** : 0,15–0,19 dans **toutes** les conditions et extensions = proche du hasard (≈ 0,17) : aucune productivité en longueur.

## 4. Raccourci d'ordre (69 %) et paires contrefactuelles
Mêmes motifs, ordre différent, effets différents (`PERMUTATION_ADJACENTE`, 300 paires strictes) : la prédiction suit la nouvelle réponse dans 0,16–0,35 des cas à 64k (inertie 0,10–0,25), 0,27–0,57 à 128k (H6n s1 : 0,573, inertie 0,08 ; H0 : 0,27–0,33). Le modèle plat H0 reste majoritairement insensible à l'ordre (le « sac de motifs » vaut 0,694 et ignore l'ordre) : son IID 0,42–0,46 est **inférieur** à ce raccourci. H6n à 128k sort du raccourci seulement partiellement (suit l'ordre dans 44–57 % des paires). Substitution d'un motif : suivi 0,51–0,63. Conclusion : le raccourci résiduel d'ordre n'est pas éliminé ; la réussite IID ne prouve pas l'usage de l'ordre.
## 5. Recul sur la hiérarchie
`HLevel` est **validé comme architecture** (perte atteignant les niveaux 1 et 2, mêmes classes, tests techniques) mais **pas comme récursion fonctionnelle** : aucun résultat n'évalue deux niveaux de concepts (`levels=2` non lancé). Frontières exactes : précision et rappel 1,000 (H6, H6n) ; frontières apprises (H3) : pas meilleures que fixes.
## 6. Effondrement
Rang effectif du vecteur de concept : 13,6 (H6, perte active, borne 64) ; 6,1–6,4 (H6n 128k). Pas d'effondrement total ; faible dimensionnalité en H6n à 128k.
## 7. Limites et suites
Pilote à 2 graines ; l'extension 128k porte uniquement sur H0/H6n (règle gelée) → pas de comparaison à budget égal des autres conditions. Suites possibles (à préenregistrer) : P2 (§ `REPORT_V21_ABS01_P2.md` : K=1 appris, K=2 par curriculum, K≥3 non), budget long + curriculum, organisations D0–D3 (implémentées et testées, non lancées).
