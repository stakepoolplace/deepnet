# Audit C5 — identité et élimination des hypothèses dans le moteur v17/v18 (avant toute expérience)

Sources lues : `v17/lang/lang.py` (`induce_stage`, `Hyp`, `Model.predict`), `v18/lang4.py` (`induce_stage4`), `v18/c4_uncert.py`, C3 `c3_dissoc.py`. Aucune donnée réservée.

## 1. Comment le moteur identifie et élimine
- `Hyp.ext = b.tobytes()` : l'identité d'une hypothèse est **son extension sur les événements d'entraînement** (vecteur booléen du corps). `best[ext]` ne garde, par extension, que l'hypothèse de plus petit nombre de bits ; l'égalité stricte (`best[k].bits > bits`) garde **la première évaluée**. L'ordre d'évaluation est celui de `ds.lits`, donc de l'ordre fixe des attributs (`A1`, `col` en premier) : à égalité de données, le choix entre `eq(col)`, `eq(shpr)`, `eq(ori)` est **déterministe et lié à l'ordre d'écriture du code**, pas aux données.
- `KBMA = 8` extensions distinctes sont conservées au plus ; `Model.predict` fait une moyenne bayésienne `2^-Δbits` de ces extensions (une par extension).
- Chaque appel à `induce` repart des événements bruts : **il n'y a pas d'élimination irréversible entre deux inductions** (aucune mémoire d'hypothèses). Conséquence (non anticipée par l'hypothèse H-A telle que formulée) : la « disparition prématurée » ne se produit **qu'à l'intérieur d'un appel et au moment de l'usage** (prédiction, choix d'expérience), pas cumulativement. C3 le confirme : engagement à 100 % sur la couleur avant dissociation, révision correcte après.
- Ce qui manque à l'agent : une **représentation de l'incertitude résiduelle exploitable pour choisir une expérience**. Les 8 extensions conservées sont des hypothèses d'extension différente ; elles ne contiennent donc jamais les rivales d'extension identique, qui sont précisément celles à départager.

## 2. Cinq niveaux d'équivalence (définitions opérationnelles pour C5)
| Niveau | Définition | Où est-il mesuré / traité |
|---|---|---|
| Syntaxique | même ensemble de littéraux | dédoublonnage trivial (déjà par nom) |
| Logique | même fonction sur tous les états possibles | non décidable ici ; approchée par psig sur sondes (§ ci-dessous) ; non revendiquée |
| Observationnelle | même corps sur les événements réels (`ext`) | classe d'équivalence R1 ; une hypothèse par `ext` en R0 |
| Interventionnelle | même prédiction sur les **interventions réalisables non effectuées** : (état déjà observé) × (autre entité cliquable) = « sondes » | `psig` ; à `ext` égal, on fusionne seulement les hypothèses de même `psig` |
| Prédictive sur situations inédites | même prédiction sur le monde de test indépendant (valeurs fraîches, propriétés dissociées) | mesurée a posteriori (`ambig_test`, Q) ; jamais fournie à l'agent |
Deux hypothèses de même extension peuvent avoir des `psig` différents : ce sont des modèles prédictifs distincts d'une même classe observationnelle (R1 les conserve, R0 non).

## 3. Taille de l'espace (pilotes sur graines de pilotage 1–4, diagnostiques)
À 150 événements : ~1 150–3 000 hypothèses positives compressives, 25–400 dans Δ = 6 bits de la meilleure (variantes syntaxiques `neq(h)`, `tX`, seuils…), 1–8 classes observationnelles, 1–8 modèles distincts après fusion par `psig`. La conservation naïve de « toutes les hypothèses proches » serait donc une explosion combinatoire de variantes syntaxiques ; l'organisation en classes puis modèles de `psig` distinct la ramène à ≤ 32.

## 4. Limites de cet audit
- `psig` n'est calculé que sur des états déjà observés (approximation : l'historique temporel n'est pas rejoué pour les sondes ni pour les candidats ; les littéraux temporels `Last/Seen/Resp` y voient une vie vide).
- Aucune garantie que `psig` identique implique équivalence logique.
- Le langage L1 ne peut pas exprimer certains mécanismes (EXP-11) : l'ensemble d'hypothèses ne contient alors pas la vérité ; un diagnostic d'adéquation (précision équilibrée de la meilleure classe sur ses propres données) est rapporté, non un indicateur de confiance.
