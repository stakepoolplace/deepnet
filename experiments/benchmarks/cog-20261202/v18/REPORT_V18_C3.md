# Rapport v18 / C3 — pertinence cognitive et sélection des connaissances (3 décembre 2026)

Préenregistrement : `PREREGISTRATION_V18_C3.md` (gel : `freeze-c3.txt`, avant exécution ; brouillon et prototype diagnostique conservés). Sorties : `results-c3-*.jsonl`, `c3-analysis.txt`, `c3-posthoc.txt`, `c3-dissoc.json`. Graines C3 (`SALT=C3`) indépendantes, 28 environnements de développement (20 à `succ` constant = ensemble primaire, 8 à régimes = secondaire), 3 graines, N ∈ {100, 400}. Langage L1, perception P1, décision, planification inchangés. Verdicts C2 inchangés (erratum : `ERRATUM_V18_C2.md`). Aucun commit/push/fusion ; validation, test et jeux réservés intacts. Acquisition passive à partir d'un collecteur privilégié.

## 1. Audit de l'objectif (diagnostique, C2) puis confirmation sur C3
Le moteur prédit **un bit** par événement (l'entité cliquée change), pondère tous les événements également, et sélectionne par longueur de description. Audit du moteur v17 sur les nouvelles graines (60 couples environnement × graine, règle de porte « main ∧ égalité ») : **non générée 23 (38 %)** (hors pool de 315 littéraux classés par MDL du littéral seul, budget d'étage épuisé avant la profondeur 3) ; **évaluée mais non compétitive sous l'objectif poolé 18 (30 %)** ; évaluée mais sans ouverture positive en entraînement 5 (8 %) ; **évaluée puis éliminée 9 (15 %)** ; sélectionnée à l'étage 2 : 5 (8 %).

## 2. Résultats préenregistrés (ensemble primaire, n = 19 environnements évaluables, N = 400)
| Hypothèse | Résultat | Verdict |
|---|---|---|
| **H-O(a)** objectif restreint aux portes (GATE, privilégié) − C00 | **+0,331 [+0,244 ; +0,408]** (Q 0,926 contre 0,595 ; Q ≥ 0,85 : 17/19 contre 3/19) | **confirmée** |
| **H-O(b)** pondération générique (C10) − C00 | +0,089 [+0,012 ; +0,169] (seuil +0,10) | **réfutée** (de peu ; seuil non modifié) |
| **H-S** sélection validée (C01) − C00 | −0,001 [−0,012 ; +0,007] | **réfutée** ; volet « parasites » mal spécifié (voir §4) |
| **H-D** expériences rééquilibrées (B) − C00 | **+0,119 [+0,043 ; +0,203]** | **confirmée** |
| **H-R** recherche élargie (W) − C00 | +0,034 [−0,007 ; +0,089] | **réfutée** |
| Interaction O×S | −0,007 [−0,014 ; −0,002] ; effet principal de O +0,085, de S −0,005 | pas de synergie |
| **H-F** (C11 : Q ≥ 0,85 dans ≥ 50 %, attribut d'appariement ≥ 0,70, leurre ≤ 0,15) | Q ≥ 0,85 : 21 % ; appariement seul 0,44 ; leurre seul 0,19 | **réfutée** |
| Écart à l'objectif de référence (GATE − C11) | +0,250 [+0,174 ; +0,324] ; R − C11 = +0,272 [+0,199 ; +0,343] | non fermé |
Q moyens N=400 : C00 0,595 ; C10 0,684 ; C01 0,594 ; C11 0,676 ; W 0,630 ; B 0,714 ; GATE 0,926. À N=100 : 0,572 ; 0,535 ; 0,576 ; 0,529 ; 0,596 ; 0,580 ; 0,708 — la pondération **nuit à N=100** (peu de données pour estimer les signatures). Courbe C00 : 0,572 → 0,595 ; C11 : 0,529 → 0,676 ; GATE : 0,708 → 0,926 : **davantage de données n'aide que si l'objectif est focalisé**. N* (médiane ≥ 0,85) non atteint hors GATE. Coût : ≈ 131 000 évaluations (C00–C11), 376 000 (W), ≈ 11 s ; 29 s pour W. Part du poids des portes sous O : 0,45 pour une fréquence de 0,28 (sous B : fréquence 0,43).
Régimes (secondaire, n = 7) : C00 0,531 ; C11 0,548 ; B 0,578 ; GATE 0,717 ; sous-tranche `succ ≠ 0` (n = 6) : 0,529 / 0,555 / GATE 0,702. H-O(a) y est confirmée (+0,186) ; aucune condition réalisable n'atteint 0,85.
Dissociation (mondes minimaux, 12 graines, identique pour C00–C11) : après la phase 1 (forme, couleur, position corrélées) le moteur s'engage à 100 % sur **la couleur** (poids moyen couleur 1,0, forme 0,0) et obtient Q = 0,43 sur le monde dissocié ; **H-X1 (incertitude conservée) réfutée** ; après la phase 2 : Q = 1,00 et poids parasite 0,00 (**H-X2 confirmée**) ; position réellement pertinente (rôle par région) : Q = 1,00, règle positionnelle conservée 92 % (**H-X3 confirmée**).

## 3. Réponses aux questions
1. **Pourquoi des régularités accessoires ?** L'objectif poolé mélange des événements dont le résultat est trivialement prédit par l'entité cliquée seule (acteurs, jetons) et des événements dont l'issue dépend d'une relation (portes, 28 % des événements, quelques ouvertures). Restreindre l'objectif aux portes élève la même machine de 0,60 à 0,93 : l'écart est dû à ce qui est prédit, pas au langage, à la perception ni à la recherche.
2. **Connaissance correcte générée mais rejetée ?** Parfois : 38 % jamais générée (pool), 30 % évaluée mais non compétitive sous l'objectif, 15 % éliminée de peu, 8 % sélectionnée. La génération (heuristique de pool par score du littéral seul) est un second facteur ; élargir la recherche ×4 ne le règle pas (+0,034).
3. **Objectif responsable ?** Oui, dans une large mesure (+0,33 avec focalisation) ; la pondération générique testée n'en récupère que ≈ 27 % (+0,089) et dégrade à N=100.
4. **Sélection défaillante ?** Non au sens testé : la validation croisée n'a aucun effet (−0,001). La mesure « conditions parasites » préenregistrée est invalide (§4).
5. **Expériences suffisamment discriminantes ?** Le rééquilibrage des types d'événements aide (+0,119, confirmée) : la distribution compte, en interaction avec l'objectif ; 3 des 20 environnements n'ont aucun positif de porte dans l'entraînement.
6. **Propriétés pertinentes sans information privilégiée ?** Pas de façon fiable : avec C11, l'attribut d'appariement n'est retenu que dans 44 % des règles relationnelles, le leurre seul dans 19 %. Dans les mondes minimaux, le moteur sait **réviser** quand des expériences dissocient, mais **s'engage sans incertitude** sur la première corrélation (couleur) avant.
7. **Corrélation superficielle contre dépendance robuste ?** Uniquement en présence d'observations dissociantes (Q 0,43 → 1,00) ; aucune conservation d'incertitude ni demande d'expérience.
8. **Modification minimale réduisant l'écart à l'oracle ?** Aucune modification testée ne le ferme : meilleure condition générique C11 0,676 (B 0,714) contre GATE 0,926 et R 0,949 (R ≥ 0,90 dans 90 % des environnements primaires, mais voir §4 sur sa nature). La combinaison O+B n'a pas été testée.
9. **Déficits restants** : (i) cible prédictive non structurée (objectif) ; (ii) génération d'hypothèses par score marginal de littéral (38 % de règles correctes jamais générées) ; (iii) engagement prématuré sans incertitude ; (iv) régimes `succ ≠ 0` (0,53–0,58, GATE 0,72) ; (v) possible insuffisance **d'économie** du langage : la zone de main exige des unions de constantes (§4) ; (vi) SEQ non rejoué.

## 4. Limites, erratum et diagnostics post-hoc (non préenregistrés)
- **La mesure de conditions parasites est invalide** : elle comptait comme parasite tout littéral x/y, y compris la zone de main. Corrigée en post-hoc (hors `cY(y,56/57)`) elle reste confondue par `cY(x,3/4)` (zone de main selon la taille). Ni H-S ni son volet « parasites » ne sont interprétables ; le diagnostic C2 sur les littéraux « parasites » est révisé par `ERRATUM_V18_C2.md`.
- **Nature de R** : prédicat d'instrument `y ≥ 54` ; exprimable en L1 par deux règles (y ∈ {56, 57}). Même la condition GATE (Q 0,93) n'utilise `cY(y,56/57)` dans aucune règle (0 %) : le moteur localise la main autrement (x de la main, `lt(y)`). La représentabilité par liste de décision est établie ; l'**économie** de la représentation (une zone de main = plusieurs constantes, seuils `<` seulement, coordonnées du coin de boîte dépendantes de la taille) est une hypothèse de déficit **expressif ou perceptif** non testée.
- GATE et R utilisent des informations privilégiées à l'entraînement : ce sont des plafonds, pas des capacités. Le prototype sur données diagnostiques a précédé C3 (seul le code et les paramètres déclarés en ont été tirés).
- Une condition (« H-O(b) ») manque son seuil de 0,011 ; aucun seuil n'a été modifié.
- Acquisition passive uniquement ; aucune évaluation décisionnelle ni exploration autonome.

## 5. Conclusion sur la question centrale
L'agent n'apprend **pas encore** à distinguer, parmi ses observations, celles qui construisent une connaissance pertinente : à langage, perception et budget constants, le même moteur apprend les relations de porte de façon fiable (Q 0,93) dès que **ce qu'il prédit** est restreint aux événements dépendants du contexte, mais pas lorsqu'on lui demande de tout prédire (0,60). Ni la correction perceptive, ni la sélection par validation, ni une recherche quatre fois plus large, ni une pondération générique simple ne comblent cet écart ; le rééquilibrage des expériences (+0,12) et la pondération (+0,09) en récupèrent chacun environ un tiers.

## 6. Suite proposée (non lancée ; préenregistrement et nouvelles graines requis)
1. **Cible structurée générique** (§5 de la consigne) : prédire séparément des classes d'événements définies sans catégories sémantiques (changement de l'entité cliquée, changement d'autres entités, apparition/disparition, changement de propriété) et induire des règles par classe ; évaluer à langage constant.
2. **Combiner** O+B (poids et équilibrage) et corriger la génération du pool (ne pas classer les constantes par leur seul score marginal).
3. Hypothèse **d'économie du langage** : seuils `≥` et/ou coordonnées centrées, testée séparément du reste.
4. Engagement prématuré : mécanisme de conservation de plusieurs hypothèses (poids bayésiens) et choix d'expériences discriminantes, dans une expérience d'exploration autonome ultérieure, **séparée** de C3.
