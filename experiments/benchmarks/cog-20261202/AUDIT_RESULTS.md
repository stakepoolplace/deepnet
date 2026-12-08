# Audit de l'hypothèse « construction de concepts abstraits » (2 décembre 2026)

Analyse en lecture seule de résultats existants. Aucune trame ni source de jeu de validation n'a été ouverte ; seules des statistiques agrégées des `.jsonl` et les `baseline_actions` des métadonnées ont été utilisées. v11 est incomplet : 181 parties réelles sur 250, `eval/results-real.jsonl` ; sur les parties présentes, v11 égale v9 jeu par jeu (écart seulement sur cd82 : 1,3 contre 1,1). Sauf mention, les chiffres viennent de `arc3-v9-20261202/eval/results-{real,gen}.jsonl` (25 jeux réels × 10 graines, 56 jeux générés × 3 graines, budget 2 000 actions, 100 % des parties épuisent le budget). Script de calcul : scratchpad de session (`a.py`, `b.py`), non versionné.

## 1. Chiffres de base

| Mesure (v9) | Dév. (12 jeux) | Validation (13 jeux) | Générés de test |
|---|---|---|---|
| niveaux par graine, somme sur les jeux | 15,3 | 10,2 | 4,07 par jeu (sur 5) |
| P(niveau ≥ 1) par partie | 0,88 | 0,54 | 0,95 |
| P(niveau ≥ 2) par partie | 0,29 | 0,09 | 0,92 |
| P(atteindre k+1 \| atteint k), tous jeux réels | 0,27 (k=1), 0,43 (k=2), 0,60 (k=3) | | 0,97 / 0,88 / 0,90 / 0,91 |
| actions niveau 1, médiane (référence humaine médiane 28 / 29) | 184 (×6,1) | 344 (×11,5) | 18 |
| actions niveaux ≥ 2, médiane / rapport à l'humain | 280 (×10,0) | 428 (×11,9) | 24,5 / 29 / 49 (niveaux 2, 3, 4+) |
| plans démentis / plans | 2 108 / 3 708 (57 %) | 891 / 1 363 (65 %) | 1 610 / 3 415 (47 %) |
| précision du modèle objet, type 0 (actions simples) / type 1 (clics) | 80 % / 85 % | 46 % / 90 % | 74 % (type 0) |
| précision du modèle absolu, type 0 / 1 | 84 % / 93 % | 90 % / 90 % | |

(Types 0/1 déduits de `arc3-v6/REPORT.md` : actions simples / clics.) Le niveau 1 de validation est atteint en médiane à 17 % du budget (344 sur 2 000) : le budget n'est pas la contrainte pour les parties qui gagnent ; il l'est pour les niveaux suivants (×12 la référence).

Faits structurants :
- **Résultats déterministes par jeu.** En validation, 9 jeux sur 13 ont un écart-type de niveaux entre graines de exactement 0 (m0r0, re86, s5i5, sb26, sk48, su15, tr87, tu93, wa30). Seuls cd82, cn04, lf52, tn36 varient (0,3–0,4). La variance de graine n'explique donc pas le plafond ; elle explique en revanche lp85 en développement (v6 3,4 ; v9 1,3 ; graines v9 : 2,1,2,1,1,1,1,2,1,1).
- **5 jeux de validation jamais gagnés** (re86, sb26, sk48, tr87, wa30) : `winFrames` = 0 sur les 50 parties, `goalMoves` ≈ 0 pour sb26 (1), sk48 (0), tr87 (0) ; plans : tr87 0, sk48 9, sb26 13. L'agent n'observe jamais un seul événement de victoire : aucun concept de but n'est constructible à partir d'une victoire jamais vue.
- **Les niveaux ≥ 2 de validation sont presque entièrement tu93** : 10 parties sur 12 ayant ≥ 2 niveaux (cd82 et lf52 : 1 partie chacune).

## 2. Le transfert entre niveaux (concept réutilisé) mesure-t-il quelque chose ?

Rapport actions / référence humaine par niveau, 47 couples (jeu, graine) avec ≥ 2 niveaux : niveau 1 médian ×6,3, niveau 2 ×9,0 ; le niveau 2 coûte moins d'actions absolues que le niveau 1 dans 40 % des cas. Pas de gain global de transfert. Mais l'effet est **hétérogène par jeu** (médianes niveau 1 → niveau 2, en actions) :
- transfert fort : tu93 396 → 50,5 (×20,8 → ×3,2 la référence), sc25 226 → 32, vc33 11,5 → 52 (×1,6 → ×2,9, déjà proche de l'humain) ;
- anti-transfert : ft09 267 → 810 (le niveau 2 humain n'en demande que 12 : ×67), ar25 262 → 595, lp85 26 → 365, cd82 328 → 938, lf52 103 → 1 082.
Lecture : quand le niveau suivant réutilise la même relation (`inside_all(same,every)` sur tu93), l'agent la reprend ; quand une règle nouvelle apparaît, il repart de zéro et paie davantage (hypothèses antérieures à écarter, plus d'états). Sur générés, la progression est quasi garantie (0,88–0,97) parce que le but est constant d'un niveau à l'autre par construction du générateur (`arc3-v6/REPORT.md`, `arc3-v5/SPLIT.md`).
Ablations de transfert : v5 sans transfert 134,0 niveaux ≥ 2 contre 129,3 pour v5 (`arc3-v5/REPORT.md`) : aucun effet mesurable ; v10 (crédit de famille de relations, 137 crédits) 156 contre 153 niveaux sur 120 parties de développement, IC95 de l'écart par graine [−1,2 ; +2,1] (`arc3-v10/NOTE.md`). La forme de transfert implémentée n'apporte rien, mais c'est un transfert de *priorités* sur des familles fixes, pas la construction de concepts.

## 3. Ce qu'ont changé v8 et v9

- **v8 (image de victoire, confirmation)** : générés de test 202,3 → 228,3 (+12,9 %, IC95 [+10,0 ; +45,3]) ; ablation sans confirmation 209,7 (−8 %, IC [+3,3 ; +38,0]) ; validation inchangée 10,10 contre 10,10 et mêmes niveaux jeu par jeu (`arc3-v8/REPORT.md`). L'information d'images intermédiaires/de fin de niveau aide quand le but est exprimable ; elle ne déplace aucun des 5 jeux à 0.
- **v9 (familles pattern/nest)** : ft09 1,0 → 2,9, lp85 2,5 → 1,3 ; validation 10,1 → 10,2 (seul lf52 1,0 → 1,1) ; générés 228,0 (`arc3-v9/REPORT.md`). Gain localisé au jeu qui a inspiré la famille, nul ailleurs. Ajouter un concept à la main ne généralise pas aux 13 jeux : ils ont d'autres règles.
- **Oracles** (`docs/ARC3_V7_PHASE_A_RESULTS_2026-12-01.md`) : avec le vrai but (oracle B), +29 % sur générés de développement ; avec un modèle exact et détection de victoire (O-E), ka59 niveau 1 en 11 actions (référence 28) alors que v9 le gagne dans 0,4 partie sur 1 et en 228 actions. Donc sur ka59 ni la perception ni la taille de l'espace ne bloquent ; le verrou est le modèle de dynamique (clics : 4/81 absolu avant M-S). M-S (concept codé à la main : « le clic transfère le contrôle ») a porté la précision des clics de 1/2 à 346/361 sur ka59.

## 4. Compatibilité avec l'hypothèse « pas de construction/réutilisation de concepts »

Compatible, mais pas démontrée : la plupart des données sont *aussi* prédites par les explications concurrentes.
Pour : (i) chaque gain réel est un concept ajouté à la main (pattern → ft09, sélection → ka59, confirmation → générés) et reste local ; (ii) la réutilisation fonctionne quand le concept existe déjà (tu93, sc25, vc33) ; (iii) coût au niveau ≥ 2 ×10–12 la référence humaine sans baisse par rapport au niveau 1 ; (iv) échec uniforme des familles fixes sur 13 règles inconnues.
Contre / limite : (i) la forme la plus simple de réutilisation (v10, v5 transfert) ne donne rien ; (ii) l'agent ne construit jamais de concept de lui-même, donc l'hypothèse n'a pas été testée *négativement* : on ne sait pas si un mécanisme de construction réussirait ; (iii) les 5 jeux à zéro victoire observée ne peuvent rien apprendre par réutilisation d'expérience de succès.

## 5. Explications concurrentes

| # | Explication | Pour | Contre |
|---|---|---|---|
| C1 | Espace d'hypothèses trop étroit par construction (grammaire fixe de prédicats) | M1 inerte sur réel (10,0 avec/sans, v6) ; ft09 1 → 2,9 en ajoutant une famille ; oracle B +29 % ; v11 manuel : règle `ka59` non exprimable (appariement de tailles) | Reformulation de la thèse « manque de concepts » : un espace plus large est un concept de plus. À distinguer par : l'espace est-il élargi *automatiquement* ? |
| C2 | Perception/segmentation | objet type 0 en validation 46 % (vs 80 % dév.) ; tu93 objAcc 0,00 mais 4 niveaux ; g50t 0,06 | O-E avec même perception résout ka59/sp80 ; absAcc 90 % en validation ; erreurs de modèle objet corrélées aux jeux où les objets se fusionnent, non démontré ici |
| C3 | Budget et recherche (2 000 actions, plans démentis 57–65 %) | 100 % des parties épuisent le budget ; niveaux ≥ 2 ×12 la référence ; O-E épuise son temps (600 s) aux niveaux 2 | L1 validation gagné en 17 % du budget médian ; 5 jeux à 0 avec 2 000 actions ; oracle O-E (budget 600 s) trouve ka59 en 11 actions |
| C4 | Pas d'information des images intermédiaires | v8 : +12,9 % générés | Aucun effet sur validation ; pas de victoire observée sur 5 jeux de toute façon |
| C5 | Coût de découverte au niveau 1 distinct du transfert aux niveaux ≥ 2 | P(L≥2 \| L≥1) = 0,17 en validation, dont tu93 ; transfert fort seulement avec règle commune | Mélange d'effets (jeux faciles seuls atteignent L2) : biais de survivant |
| C6 | Preuve de but bruitée | 65 % de plans démentis ; hedge à p = 0,5 sur m0r0, cd82 ; v8-nogoal −2 % seulement | Le but pursuivi est souvent plausible (approach_all(same,every) sur m0r0) mais le niveau 1 est quand même ×11 la référence |
| C7 | Chance / variance de graine | lp85 dév. instable (1,3–3,4 selon version/graine) | En validation 9 jeux sur 13 ont σ = 0 : pas la cause du plafond |
| C8 | Mécanismes de jeu absents de toute famille (validation) | 5 jeux sans aucune victoire ; m0r0, s5i5, su15 à exactement 1 niveau pour toutes les versions v6–v11 | Non vérifiable sans lire les jeux (interdit) ; indistinguable de C1 sur ces données |
| C9 | Biais d'évaluation (13 jeux, 9e réutilisation, tous les agents quasi égaux) | IC larges (±1–3 niveaux) | n'explique pas le plafond, seulement la faible puissance |

## 6. Observations discriminantes

- Si *construire/stocker/combiner/réutiliser* est le verrou : (a) la même règle de victoire, mise sous une apparence différente (échelle, couleur, permutation d'acteurs), doit coûter autant que de zéro ; elle doit coûter nettement moins après qu'un mécanisme de stockage existe ; (b) les échecs aux niveaux ≥ 2 doivent se concentrer là où une relation *appartient* à la bibliothèque mais sous nouvelle paramétrisation ; (c) des jeux composant deux concepts connus doivent échouer plus que chaque concept seul.
- Si C1 (espace étroit) domine : l'oracle « but exact injecté » doit redresser les niveaux ; si l'échec persiste avec but exact (comme dans oracle B : 4 combinaisons sur 6 sous 4,3 niveaux), C1 seul ne suffit pas.
- Si C3 domine : le même agent avec 10× d'actions doit gagner des niveaux en plus ; sinon non.

## 7. Cinq mesures diagnostiques peu coûteuses

1. **Courbe niveau 1 → niveau 2 par règle partagée** (fichiers existants, quelques minutes) : classer les jeux réels de développement (où l'on peut lire la règle sans interdit) par « règle identique entre niveaux » ou non, puis comparer le rapport actions N2/N1 (déjà calculé : tu93, sc25, vc33 contre ft09, ar25, lp85). Prédiction concept-reuse : ratio < 0,3 si règle partagée, > 1 sinon ; C5/biais de survivant : ratio indépendant de la règle.
2. **Réutilisation synthétique contrôlée** : sur le banc de jeux générés, répéter le même jeu avec re-habillage (couleurs, échelle, ordre des acteurs) en séquence de 5 niveaux ; mesurer actions niveau 1 contre niveau k. Comparer v9, v9-sans-transfert, v10. Isole le coût du « concept réutilisé » de C2/C3.
3. **Budget ×5 sur les jeux de développement à 1 niveau** (bp35, dc22, ls20, r11l, sp80 : niveau 2 jamais atteint) : si le niveau 2 reste jamais atteint, C3 est écarté ; sinon la contrainte est l'efficacité de recherche.
4. **Ablation de perception** : sur les générés, remplacer la segmentation par la vérité terrain d'objets ; le saut (`objAcc` 74 % type 0) mesure C2 sur ce banc ; sur réel, comparer par jeu `objAcc` type 0 et niveaux (corrélation sur 25 jeux : déjà calculable ; g50t, sk48, re86 ont objAcc < 0,45 et 0 ou 0,5 niveau).
5. **Exploration contre but introuvable** : pour chaque partie à 0 niveau, taux d'actions de type « test d'action non essayée » (`tests`/`actionsUsed` = 0,91 en validation à 0 niveau, 0,8 en moyenne ; la sémantique exacte du compteur `tests` n'est pas documentée dans le jsonl, à vérifier dans le code avant citation) ; ajouter un compteur de couverture d'états distincts et du premier changement de score/niveau. Distingue exploration coûteuse (C3) de but introuvable (C8/C1).

## 8. Conclusion

Les données sont compatibles avec la thèse d'une origine commune « absence de concepts construits », mais elles ne la distinguent pas de C1 (espace de buts/dynamiques fixé à la main), qui prédit les mêmes gains locaux et les mêmes échecs de généralisation. Éléments défavorables à une origine unique : la dissociation modèle/but (ka59 : but exprimable, modèle de clic insuffisant), les 5 jeux sans aucune victoire observée (problème d'exploration avant tout apprentissage de concepts), et la nullité du transfert de priorités (v5, v10). Une validation propre exigerait un mécanisme réellement constructif (non codé à la main) et un banc de règles inconnues, non les 13 jeux déjà utilisés neuf fois.
