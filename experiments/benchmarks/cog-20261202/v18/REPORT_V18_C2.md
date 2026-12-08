# Rapport v18 / C2 — réévaluation de l'induction avec perception correcte (3 décembre 2026)

Préenregistrement : `PREREGISTRATION_V18_C2.md` (gel sha256 : `freeze-c2.txt`, écrit avant toute exécution confirmatoire). Sorties : `results-c2-*.jsonl`, `c2-analysis.txt`. 28 environnements EXU (EXCH/UNLOCK2, graines salées indépendantes) + 10 SEQ, développement uniquement ; moteur d'induction v17 **inchangé** ; aucun commit/push/fusion ; validation et test intacts. Acquisition **passive** à partir d'un collecteur **privilégié** (niveaux 0-9 atteints) : ce n'est pas une démonstration d'exploration autonome. **Résultat global : négatif pour l'induction.**

## 1. Résultats préenregistrés (verdict mécanique / évaluabilité)
| Hypothèse | Résultat | Verdict |
|---|---|---|
| H1 effet de la perception (P1-L1 − P0-L1, N=400) | +0,006 [−0,003 ; +0,017], n=26 | **réfutée** (pas d'effet sur le moteur) |
| H1b effet du langage sous P1 (P1-L1 − P1-L0) | +0,076 [+0,010 ; +0,147] | réfutée (sous le seuil 0,10) ; interaction +0,005 [−0,005 ; +0,017] |
| H2 induction fiable | Q(P1-L1, 400) ≥ 0,85 dans **15 %** des environnements (seuil 60 %) ; Q médian 0,50 | **réfutée** (l'écart-type médian 0,000 est un artefact : prédiction constante « pas d'ouverture ») |
| H3 bon attribut / rejet du leurre | sur 84 règles, 41 contiennent une égalité : attribut d'appariement seul 17 (0,41), leurre seul 14 (0,34), autre 10 ; 43 sans relation | **réfutée** |
| H4 écart d'induction (situation B) | R ≥ 0,90 dans 61 % (17/28 ; seuil 70 %) ; R − Q(P1-L1) = **+0,294 [+0,218 ; +0,366]** | verdict mécanique **réfutée** (première condition à 61 %) ; la condition d'écart est fortement satisfaite. Aucun seuil modifié. |
| H5 informativité (situation C) | P1-O1 (N=2000) − P1-L1 (N=400) = −0,009 [−0,071 ; +0,051] ; N* non atteint | **réfutée** : davantage d'expériences n'aide pas le moteur |
| H6 généralisation | médiane des |Δ| mixte/aléatoire = 0,000 ; niveaux ≥ 2 vs 0-1 : −0,009 | mécaniquement confirmée mais **peu informative** (Q ≈ 0,5 partout, aucune connaissance à généraliser) |
| H7 régimes `succ ≠ 0` | évaluable (7 environnements) ; Q(P1-L1, succ ≠ 0) = 0,569 ; contrôles privilégiés sur succ ≠ 0 (n=8) : R poolé 0,74 ; Rreg 0,804 ; Rmap 0,908 | **réfutée** ; règle D/E : Rreg ≥ 0,80 → D mécanique, mais 0,804 est au seuil et Rmap gagne encore +0,10 : **D/E non départagés** |
| H8 suffisance expressive de L1 | fraction non séparable 0,000 dans 100 % des environnements | mécaniquement confirmée mais **non discriminante** (la signature de ~4000 littéraux rend chaque événement unique) ; variante post-hoc sans littéraux de position (`diag_h8b.py`) : médiane 0,010, erreur minimale médiane 0,005, 0/28 > 0,05 : toujours non discriminante. L'insuffisance du langage n'est ni démontrée ni exclue par ce test. |
| H9 suffisance de l'état instantané | couverture atteinte 28/28 (≈ 18 500 événements, 2 940 couples (état, clic) distincts, 1 384 répétés, 1 372 à historiques multiples, niveaux 0-9) ; régimes ≥ 2 dans 8 environnements ; **0 conflit** (aussi avec 2 clics d'historique) | **confirmée** dans ce périmètre : la représentation instantanée est adéquate ; rien n'est conclu sur la mémoire hors périmètre |
| H10 SEQ | 10 environnements, 0 conflit instantané ; Q(L1) = 0,688 (< 0,75) ; L0 0,681 ; exactitude 0,871 contre base 0,877 | critère d'extension (Q < 0,75 **et** non séparable > 0,05) : non satisfait (le test de non-séparabilité est non discriminant) ; **non conclusif**. Strates (L1) : ordre correct 0,50, ordre incorrect 0,94, premier élément 0,89, éléments suivants 0,82, changement 0,41, absence de changement 0,94, discriminant 0,78, mêmes états/historiques différents 0,88 : le moteur prédit « pas d'effet » presque partout. Aucune mémoire n'est justifiée (états visibles, 0 conflit). |
| H11 faux positifs | voir §4 | diagnostic |

Décision (§6) : A (induction fiable) **non satisfaite** ; B formellement non satisfaite (61 % < 70 %) bien que l'écart R − moteur soit de +0,29 ; C **non satisfaite** (plus de données n'aide pas) ; D/E : régimes `succ ≠ 0` — D mécanique, E non exclue (Rmap) ; SEQ non conclusif ; conflits d'état : 0.

## 2. Courbes d'acquisition (Q moyen sur les tranches informatives ; moyenne de 3 graines)
| N expériences uniques | P0-L0 | P1-L0 | P0-L1 | P1-L1 |
|---|---|---|---|---|
| 10 | 0,508 | 0,507 | 0,502 | 0,504 |
| 20 | 0,501 | 0,500 | 0,500 | 0,498 |
| 50 | 0,503 | 0,506 | 0,505 | 0,525 |
| 100 | 0,507 | 0,507 | 0,553 | 0,568 |
| 200 | 0,514 | 0,518 | 0,554 | 0,570 |
| 400 | 0,515 | 0,516 | 0,585 | 0,592 |
Q médian P1-L1 : 0,50 à tous les N. Sur 400 expériences uniques, seulement ≈ 112 sont des événements de la tranche (≈ 6 à N=20, ≈ 29 à N=100), dont une minorité d'ouvertures. Règle principale stable entre graines (N=400) dans 46 % des environnements ; N de stabilisation médian 200. Coût P1-L1 N=400 : ≈ 134 500 évaluations (budget 150 000), ≈ 3 900 littéraux candidats, 11 attributs, ≈ 10 s ; TPR 0,43, TNR 0,75, couverture 1,00.

## 3. Ce qui explique l'échec du moteur (diagnostic post-hoc, non préenregistré : `diag_i.py`)
- **Perception** : exclue comme cause principale du moteur (H1 ≈ 0 ; fidélité 1,00). Elle a pourtant été décisive pour la **représentabilité** : avec la règle exhaustive « main ∧ égalité », B − A = +0,224 (C1).
- **Recherche** : exclue comme cause principale : la règle de référence R (main ∧ égalité) n'est **pas** plus courte au sens du moteur que le modèle nul à l'étage 1 (p. ex. 381 bits contre 384 en 01-0) ; les règles trouvées à l'étage 1 (« X plus petit que Y en ordonnée », « largeur de X = 6 ») expliquent les réponses des acteurs/jetons, majoritaires dans l'étiquette unique « l'entité cliquée répond », pas les portes.
- **Étages suivants** : à l'étage 2, le gain MDL de R sur le résidu est positif dans 5 des 8 environnements examinés (jusqu'à +86,6 bits en 08-0) ; le moteur y trouve la bonne égalité (p. ex. `eq(shpr)` en 02-3 et 08-0) mais la **conjoint à un littéral positionnel parasite** (`cY(x,4)`, `eq(w,x)`) qui réduit la couverture (TPR bas), avec seulement ≈ 20–30 positifs de porte.
- Lecture : le déficit dominant est dans **l'objectif et la sélection de l'induction** (étiquette poolée sur des mécanismes hétérogènes, peu d'ouvertures, conjonctions parasites), pas dans la perception, ni le budget, ni (démontrablement) le langage. Plus de données (N=2000) n'y change rien (H5).

## 4. Faux positifs (H11) — sur un modèle globalement peu fiable
- **Unlock2** (794 FP ; TP 192, FN 455, TN 7145) : main vide 427 (54 %) ; jeton de mauvaise étape 279 (35 %) ; paire non appariée avec égalité perçue vraie 61 (8 %) ; appariée sans progression 25 (3 %) ; déjà ouverte 2. Origine : la règle apprise se déclenche sans la **condition contextuelle** (main occupée, bonne étape) : le langage contient pourtant la constante de zone de main (`cY(y,56)`), donc c'est une **erreur d'induction** (sélection de littéraux), pas un manque d'expressivité démontré.
- **Exch** (1 475 FP) : paire non appariée avec égalité vraie sur l'attribut de la règle 1 315 (89 % ; attribut insuffisant/mauvais : 14 règles sur 41 reposent sur le leurre) ; déjà ouvert 150 (10 %) ; apparié sans progression 10.
- Les 35 « apparié sans progression » (≈ 2–3 %) devraient être nuls : erreur d'étiquetage de l'instrument (l'étiquette est un changement perceptif de l'entité) ou de perception résiduelle ; **non élucidé**.
- Contre-exemples minimaux reproductibles : `c2-analysis.txt` (environnement, graine, niveau, état générateur, attributs perçus de la cible et de la main).

## 5. Robustesse du perceur (`test_perceiver.py`, 20 contrôles OK, 3 limites documentées)
64 combinaisons forme × taille × rotation perçues en entier à la position de la main ; l'ancien perceur tronque 8/8 formes de taille 2 (régression) ; jauge (rangées 62-63) exclue et non fusionnée ; invariants de rotation/échelle corrects pour les 4 formes chirales ; bords ; recoloration ; formes de la banque distinguées. **Limites documentées** : un objet multicolore est une entité de couleur majoritaire ; un cadre d'activation devient une seconde entité ; la disparition supprime l'entité sans lien d'identité (l'identité individuelle est la case 4×4 du centre). Hypothèses codées en dur : fond = couleur la plus fréquente, composantes 8-connexes, rangées ≥ 62 ignorées, couleur majoritaire, invariants à échelle entière 2/3 et 4 rotations. La coupe à 62 est une **correction locale liée à la géométrie du générateur**, pas une segmentation fonctionnelle générale.

## 6. Réponses aux dix questions
1. **Part des échecs v17 attribuable au défaut perceptif** : totale pour l'échec de la règle exhaustive de référence (C1 : 0,81 → 0,97), **nulle pour le moteur** (C2, H1 : +0,006). Le défaut a masqué la représentabilité mais n'était pas la cause de l'échec d'induction : sans lui, le moteur échoue encore (Q 0,59).
2. **Expressivité de L1 dans le périmètre** : la règle simple suffit pour `succ = 0` (R ≥ 0,90 dans 61 % poolé ; 0,97 en C1 avec régime unique) ; pour `succ ≠ 0` elle exige le régime et/ou une correspondance de valeurs (Rreg 0,80, Rmap 0,91). Pas d'insuffisance démontrée ailleurs ; H8 est non discriminant.
3. **Découverte autonome avec perceur corrigé** : **non** de façon fiable (Q 0,59 ; 15 % des environnements ≥ 0,85 ; bon attribut seul dans 17 règles sur 84).
4. **Expériences informatives nécessaires** : aucune valeur de N de la grille (jusqu'à 400 uniques, 2 000 pour O1) n'atteint 0,85 en médiane ; N* indéterminé.
5. **Généralisation** : non évaluable de façon informative (peu de connaissance acquise) ; Q identique sur test aléatoire.
6. **Régimes `succ ≠ 0`** : le moteur y échoue (0,57) ; D (contexte/régime) et E (correspondance de valeurs) ne sont pas départagés (Rreg 0,804 ; Rmap 0,908).
7. **SEQ** : aucune mémoire temporelle ni état latent n'est justifié (0 conflit, marques visibles) ; le moteur ne l'apprend pas (Q 0,69) ; une extension du langage n'est ni démontrée ni exclue (test de non-séparabilité non discriminant).
8. **Faux positifs Unlock2** : essentiellement contexte manquant dans la règle apprise (main vide/mauvaise étape : 89 %) ; erreur d'induction ; ≈ 3 % inexpliqués.
9. **Déficit cognitif subsistant après correction des défauts d'implémentation** : l'**induction** (objectif sur étiquette poolée, sélection de conjonctions parasites, peu d'ouvertures) ; secondairement, la gestion des changements de régime ; SEQ non résolu.
10. **Évolution minimale justifiée** : aucune extension du langage ni mémoire. Les données justifient de **tester une modification de l'objectif/sélection d'induction à langage constant** (p. ex. cible conditionnée par type de réponse ou régularisation/validation de stabilité contre les littéraux positionnels), sur des graines indépendantes nouvelles, avec préenregistrement ; puis le traitement des régimes.

## 7. Limites
- Collecteur privilégié mixte ≠ joueur aléatoire de v17 : les niveaux de Q ne sont pas comparables terme à terme ; l'entraînement n'a pas été mesuré sur flux aléatoire.
- L'étiquette du moteur (l'entité cliquée change) mélange les mécanismes ; elle est héritée de v17 (inchangée à dessein).
- H6 et H8 sont mécaniquement confirmées mais non informatives ; H4 est « réfutée » par sa première condition alors que l'écart est large.
- R/Rreg/Rmap sont des contrôles à sélection privilégiée ; le diagnostic §3 est post-hoc (8 environnements) ; les causes sont des hypothèses pour C3, non des résultats confirmatoires.
- Environnements de développement uniquement ; confirmation indépendante requise sur de nouvelles graines (aucune graine C2 ne doit être réutilisée comme confirmation d'une modification adaptée à ces résultats).
