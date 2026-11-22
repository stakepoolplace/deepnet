# Diagnostic du contrôleur (post-MVP 2/2b) — REPORT

Worktree `/home/eric/git/deepnet-cog-diag`, branche `cog-diag`, paquet `fr.rcrn.cogloop.diag`. Protocole : `PREREGISTRATION.md` (commité AVANT toute mesure ; amendements 1 et 2 commités avant les mesures concernées ; aucun seuil modifié).
Ne requalifie PAS les verdicts négatifs de MVP 2/2b. Aucune classe existante modifiée. CEST-15 inchangé. Rien n'est poussé. Validation seulement (TEST jamais touché). 126 tests `fr.rcrn.cogloop.**` verts.
Résultats bruts : `results/` (`d1_actions.csv.gz`, `d2_*`, `d3_*`, `d4_episodes_*.csv`, `d5_eval_*.csv`, journaux d'entraînement), agrégats `results/d*_summary.txt` (scripts `tools/analyze_d*.py`).

## Résumé (une page)
1. **Établi** — le réseau 2b FULL classe très bien les actions LÉGALES sur petites instances : dans les états encore faisables, l'action légale la mieux classée est optimale dans 94,9 % des cas (top-3 : 99,7 %). L'action choisie est optimale à 90,9 %, illégale 4,5 %, tolérée (succès préservé mais optimum dégradé) 3,4 %, destructrice 1,2 %. L'écart de succès (0,67 contre 0,83 pour le glouton sur ces instances) ne vient donc PAS d'un mauvais classement des actions ni d'illégalités fréquentes.
2. **Établi** — la perte vient surtout de l'**ordonnancement temporel** : première perte de faisabilité attribuée à l'action = ATTENTE_INDUE (WAIT alors qu'un START nécessaire était possible) 60 % (2b) / 54 % (MVP 2), MAUVAISE_PRIORITE 13 %/11 %, ABORT destructeur 3 %/9 %, ILLEGAL 0 % (une action rejetée ne change pas l'état). 66 % (41/62) de ces pertes surviennent ≤ 5 décisions après un événement exogène. Mais seuls 62/150 échecs ont une perte directement attribuée ; 44 autres ont consommé la marge par une dégradation attribuée avant un événement, 44 n'ont aucune dégradation attribuée (échecs exogènes/inévitables en ligne : limite).
3. **Établi** — les cibles de Teacher sont contaminées : 25,1 % (expert) / 26,0 % (politique) des états faisables contiennent ≥ 1 action substantielle de MÊME valeur optimale étiquetée négative (58 % si l'on ajoute les actions « tolérées », surtout WAIT) ; 33 % (hors réversibles) de la masse du terme μ pèse sur des actions de valeur optimale ou tolérée (41 % en comptant les « réversibles »), 57 % sur des actions illégales (négatifs corrects). 21 % des états visités par la politique n'ont aucun plan (`found=false`) et sont sautés à l'entraînement ; 20 % sont déjà infaisables.
4. **Établi** — `hypo` est un bon classeur global de légalité (AUC 0,982, ECE 0,021, Brier 0,037) mais ni précis ni central dans la décision : précision du top-1 par état 0,74 (0,83 hors états sans START prêt), taux d'acceptation du START choisi 0,87, START choisi = top-1 hypo seulement 54 %. Le « 87 % » de MVP 2 est donc bien un taux d'acceptation, pas la qualité de hypo.
5. **Établi** — la cardinalité (distracteurs à problème constant, optimum/glouton/B100 inchangés) dégrade modestement sur petites instances (k=16 : −5,5 pts sur VAL_ID) et fortement sur grandes (VAL_CAL : −16 pts à k=16, −24 à k=32), par attraction de START sur les distracteurs (rejets/épisode 2,7 → 59 à k=32), PAS par saturation (tanh diminue avec k) ni par dérive de représentation (cos 0,02–0,06) ni par la normalisation de sortie (masse utile ×0,93–1,05).
6. **Établi (négatif)** — D5a : le bras sans mémoire ni récurrence fait AUSSI BIEN que FULL (0,640 vs 0,605 sur 3 graines) : mémoire/gate/récurrence ne sont pas nécessaires. D5b : la modification désignée par les règles (cible fondée sur la valeur, M_val) est NÉGATIVE : 0,485 vs 0,640 (−0,155, signe négatif sur 3/3 graines) ; pas d'extension à 10 graines.
7. **Recommandation** : le cadrage « apprendre à guider la recherche » est JUSTIFIÉ par la règle pré-enregistrée (top-3 légal optimal 99,7 % ≥ 90 %), avec les limites ci-dessous ; l'imitation d'une action unique (même corrigée par la valeur) ne l'est pas.

## D1 — Audit des cibles (VAL_ID, nNeeded ≤ 6 : 46 instances ; 819 états expert, 8 487 états politique 2b FULL graines 1–10 ; tous prouvés, 0 tronqué)
Valeurs de référence : `ExactSolverFix` (voir « Correction du solveur » ci-dessous). Classes : EQ (même valeur optimale), TOL (succès préservé, optimum dégradé), DESTR (but infaisable après l'action), ILLEGAL.
| mesure (états faisables prouvés) | expert | politique 2b |
|---|---|---|
| m2 tel qu'écrit (≥ 1 action EQ∪TOL non étiquetée) | 93,1 % | 91,7 % — trivial : les START inutiles puis ABORT dans le même tick ne coûtent rien |
| **m2\*** (actions substantielles seulement ; I_val = m2\*/0,25) | 60,3 % | **58,1 %** (I = 2,32) |
| dont ≥ 1 action substantielle de valeur OPTIMALE ÉGALE non étiquetée | 25,1 % | 26,0 % |
| START légaux non étiquetés qui sont EQ / EQ∪TOL (substantiels) | 74,7 % / 89,0 % | 69,5 % / 83,9 % |
| WAIT légaux non étiquetés EQ / EQ∪TOL | 46,9 % / 98,2 % | 19,9 % / 89,0 % |
| ABORT substantiels non étiquetés EQ / EQ∪TOL | 12,9 % / 59,4 % | 16,8 % / 56,8 % |
| m3 : plans tronqués à 20 000 | 0 / 819 | 0 / 8 487 |
| m3 : états sans plan (sautés par `episodeLoss`) | 53 / 819 (6,5 %) | 1 796 / 8 487 (**21,2 %**) |
| états infaisables (politique déjà perdue) | 53 | 1 739 (20,5 %) |
| étiquettes de Teacher sur actions non optimales | 1 / 961 | 86 / 7 498 (1,1 %) |
| écart valeur solveur d'origine / corrigé | 1 / 819 | 152 / 8 487 (1,8 %) |
m4 (effet de μ, politique 2b, états avec plan) : masse de −log(1−p) sur actions bien formées de cible nulle : ILLEGAL 57,0 %, EQ 34,0 %, TOL 6,8 %, DESTR 2,2 % ; hors « réversibles » : EQ∪TOL = 33,1 % (m4\*, I = 1,65).
m5 : action légale la mieux classée optimale 94,9 %, optimale dans le top-3 99,7 % ; classe de l'action choisie : EQ 90,9 %, ILLEGAL 4,5 %, TOL 3,4 %, DESTR 1,2 %.
Lecture : (b) du brief est CONFIRMÉ en ampleur (un quart des états ont une alternative réellement équivalente pénalisée comme négative), mais les étiquettes elles-mêmes sont presque toujours optimales (≥ 98,9 %) et les états tronqués n'existent pas à cette taille. **Règle R1 : tenue** (m2\* 58 % ≥ 25 % ; m4\* 33 % ≥ 20 %).

## D2 — Qualité de `hypo` (VAL_ID + VAL_CAL, 10 graines, 47 811 décisions 2b ; 68 726 MVP 2)
| | prévalence | AUC | précision / rappel @0,5 | Brier | ECE | top-1 hypo prêt (tous états / états avec ≥ 1 prêt) | acceptation START choisi | START choisi = top-1 hypo | AUC intra-état |
|---|---|---|---|---|---|---|---|---|---|
| 2b | 0,131 | 0,982 | 0,835 / 0,742 | 0,037 | 0,021 | 0,736 / 0,828 | 0,872 | 0,544 | 0,977 |
| MVP 2 | 0,141 | 0,971 | 0,799 / 0,785 | 0,043 | 0,018 | 0,757 / 0,835 | 0,845 | 0,453 | 0,980 |
**R2** : « fiable » (AUC ≥ 0,90 ET top-1 ≥ 0,90) : NON ; « non fiable » (AUC < 0,80 OU top-1 < 0,75) : OUI pour 2b (0,736) par la règle telle qu'écrite — mais cette métrique est plafonnée par les états sans aucun START prêt (conditionnelle : 0,83) ; l'AUC est excellente. Lecture honnête : hypo est bien calibrée et discrimine bien globalement, elle est imprécise en tête de liste et NE guide PAS la décision (accord 54 %).

## D3 — Distracteurs (tâches déconnectées : 1 mode, durée 1, demande 0, sans stock)
Témoin : optimum du solveur identique pour 60/60 instances à k ∈ {4,8,16,32} ; glouton (0,833) et B100 (0,850) strictement inchangés. FULL 2b, 10 graines :
| k | succès VAL_ID | succès VAL_CAL (20 inst., 5 graines) | masse utile START+ABORT (ratio vs k=0) | argmax inchangé (rejeu apparié, VAL_ID/CAL) | saturation tanh k=0 → k | LayerNorm >2 | dérive cos |
|---|---|---|---|---|---|---|---|
| 0 | 0,695 | 0,610 | 1 | — | 0,388 / 0,430 | 0,021 | 0 |
| 16 | 0,640 (−5,5) | 0,450 (**−16**) | 1,027 / 0,934 | 0,897 / 0,921 | 0,279 / 0,342 | 0,023 | 0,044 / 0,022 |
| 32 | 0,587 (−10,8) | 0,370 (−24) | 1,047 / 0,927 | 0,869 / 0,884 | 0,256 / 0,302 | 0,023 | 0,057 / 0,037 |
NO_GATE (5 graines, VAL_ID) : −4,3 pts à k=16, −9,3 à k=32 (même profil). **R3** : ambiguë sur le jeu (VAL_ID −5,5 < 10 ; VAL_CAL −16 ≥ 10 ; argmax changé 10,3 %/7,9 % < 20 %) ; quelle que soit la lecture, I_hier = |1−ratio|/0,30 ≤ 0,22 et I_reinj = 0 (la saturation baisse) : aucune des deux modifications n'est éligible. Mécanisme : la probabilité fuit vers les START de distracteurs (pDist 4–13 %), puis rejets (« déjà fait ») — un effet de cardinalité RÉEL sur grandes instances mais d'ordre distinct de la normalisation/saturation. Amendement 2 a décrit R3 comme « zone intermédiaire » sur la seule base de VAL_ID (VAL_CAL non encore disponible) ; la conclusion d'éligibilité est inchangée.

## D4 — Première perte de faisabilité (FULL 2b ; 460 épisodes VAL_ID nNeeded ≤ 6, succès 0,674 ; MVP 2 : 0,663)
| cause de la 1re infaisabilité attribuée à l'action | 2b (62 épisodes) | MVP 2 (65) |
|---|---|---|
| ATTENTE_INDUE | 37 (59,7 %) | 35 (53,8 %) |
| AUTRE (WAIT sans START nécessaire possible, abandon inutile…) | 12 (19,4 %) | 13 (20,0 %) |
| MAUVAISE_PRIORITE | 8 (12,9 %) | 7 (10,8 %) |
| MODE_LENT | 3 (4,8 %) | 3 (4,6 %) |
| ABORT_DESTRUCTEUR | 2 (3,2 %) | 6 (9,2 %) |
| STOCK_GASPILLE / RESSOURCE_BLOQUEE / ILLEGAL | 0 | 1 / 0 / 0 |
POST_EVENEMENT (≤ 5 décisions après un événement exogène) : 41/62 (66 %) 2b ; 36/65 (55 %) MVP 2. Échecs 2b : 150 = 62 perte directe (41 %) + 44 infaisables après une dégradation attribuée antérieure (marge consommée ; 29 %) + 44 sans aucune dégradation attribuée (29 %, exogène/inévitable en ligne). Rejets/épisode 1,2 (2b). Premières DÉGRADATIONS (toute) : ATTENTE_INDUE 90, AUTRE 77, MAUVAISE_PRIORITE 37 sur 216 épisodes.
**R4** : cause dominante = ATTENTE_INDUE (≥ 40 %) ; famille « ordonnancement » (4+5+6) = 77 % (2b) ⇒ renforce la valeur (M_val) et fait émerger l'hypothèse « réseau classe, exécuteur exact vérifie ». Famille « irréversible » (2+3) 3 %, ILLEGAL 0 % : ni consommation irréversible ni légalité ne sont la cause dominante sur ces instances (contredit en partie (f) du brief : les actions hors plan ne sont presque jamais fatales ; ce qui l'est, c'est de laisser passer du temps).

## D5 — Entraînement (validation seulement ; même budget que 2b)
Succès moyen (VAL_ID, VAL_CAL moyennés ; graines 1–3 : 3 réseaux par bras) :
| bras | s1 | s2 | s3 | moyenne | abandons/ép VAL_ID | rejets/ép VAL_ID |
|---|---|---|---|---|---|---|
| FULL 2b (existants, même harnais ; reproduit diag_2b) | 0,621 | 0,663 | 0,533 | **0,605** | 0,2–1,2 | 0,8–1,2 |
| D5a NO_MEM (sans emplacements ni état récurrent) | 0,575 | 0,683 | 0,663 | **0,640** | 2,5–3,1 | 1,1–1,4 |
| D5b NO_MEM + M_val | 0,313 | 0,667 | 0,475 | **0,485** | 0,2 | 0,7–1,7 |
**Règle D5a** : NO_MEM ≥ FULL − 0,03 (+0,035) ⇒ mémoire/récurrence NON nécessaires, base = NO_MEM (3 graines : variance entre graines ±0,06, à interpréter avec prudence). **Sélection D5b** : I_val 2,32 > I_leg 2,12 > I_hier 0,09 ≥ I_reinj 0 ⇒ M_val (écart faible avec M_leg, non testée). **Règle D5b** : gain −0,155 (≥ +0,08 requis), signe négatif 3/3 ⇒ **NÉGATIF**, pas d'extension à 10 graines, pas de seconde modification. Constat descriptif : M_val réduit les abandons (2,5–16 → 0,2–1,6/ép) mais réduit aussi les START (8,7 → 6,1 par épisode VAL_ID) ; hypothèse NON testée : la cible uniforme incluant WAIT (EQ) apprend l'attentisme, compatible avec D4 (ATTENTE_INDUE dominante).
La condition de repli (« légalité et pertinence fiables mais ordonnancement faible ») n'est qu'en partie observée (rejets/abandons faibles pour M_val mais pas mesure d'acceptation) ; la nouvelle hypothèse ci-dessous est proposée sur la base de D1/D4 et non de D5.

## Correction du solveur (à décrire, appliquée derrière un drapeau ÉTEINT dans un nouveau fichier)
`ExactSolverFix` (copie de `env.ExactSolver`, identique drapeaux éteints : testé). Défauts de l'`ExactSolver` d'origine depuis un état atteint par une POLITIQUE (détectés par comparaison à une force brute BFS depuis des états intermédiaires ; non détectés par les tests existants qui partent de l'état initial) : (1) jamais d'abandon volontaire d'une tâche utile en cours (relance dans un mode plus rapide) ; (2) abandon forcé d'un producteur de stock en cours hors fermeture. Effet mesuré : valeur pessimiste dans 1,8 % des états visités par la politique (152/8 487), 1/819 pour l'expert ; étiquettes de Teacher non optimales : 1,1 %. Impact sur MVP 2/2b : faible (≤ 2 % des états), non requalifié.

## Causes classées par poids (ce qui explique le plus l'écart de succès)
1. **Temps perdu par attentisme/ordre** (ATTENTE_INDUE + MAUVAISE_PRIORITE + MODE_LENT : 77 % des 1res pertes attribuées ; plus la marge consommée avant événement) — établi sur petites instances.
2. **Événements exogènes mal absorbés** (66 % des pertes attribuées ≤ 5 décisions après un événement) — établi comme corrélation, pas comme cause isolée.
3. **Échecs non attribuables en ligne** (29 % des échecs) — limite de la méthode (futur inconnu).
4. **Cardinalité / distracteurs** : effet réel et croissant avec la taille (−5 à −16 pts à k=16) — établi, mécanisme = fuite vers distracteurs, non saturation.
5. **Contamination des cibles** (25 % des états) et **états sans plan** (21 % sautés) — établi comme mesure ; son effet CAUSAL sur le succès n'est pas établi (M_val négatif ; M_leg non testée).
6. Mémoire/gate/récurrence : sans effet (D5a) — établi.
Écartés : légalité/ILLEGAL (0 % des pertes), consommation irréversible (3 %), saturation tanh/LayerNorm (baisse avec k), troncature des plans (0), normalisation de sortie (masse utile stable).

## Décision pour la suite (recommandation chiffrée)
- **Guidage de la recherche : JUSTIFIÉ** par la règle pré-enregistrée (top-3 légal optimal 99,7 % ≥ 90 %, top-1 94,9 %). Cette règle est évaluée sur petites instances (nNeeded ≤ 6) et sur des états de survivants (faisables) : à confirmer sur VAL_CAL avant tout engagement. Nouvelle HYPOTHÈSE (non implémentée) avec séparation appris/calculé : le réseau classe/propose les K = 3 meilleurs candidats (START/WAIT), l'exécuteur exact vérifie la légalité et une recherche bornée (≤ 100 évaluations, comme B100) départage ; critère de succès à pré-enregistrer : ≥ 0,70 de succès sur VAL_CAL avec ≤ 84 évaluations (B100 : 0,60 VAL_CAL, glouton 0,70) ; réfuter si ≤ glouton.
- Ne PAS poursuivre : M_val tel quel (−15,5 pts), mémoire/gate (aucun gain), réinjection/hiérarchique (non éligibles).
- À tester à moindre coût avant : règle de supervision « ne jamais WAIT tant qu'un START nécessaire est légal sauf marge » comme CALCUL (exécuteur), pour mesurer la part du temps perdu récupérable sans apprentissage ; M_leg (I = 2,12), non testée ici.

## Limites
Petites instances seulement pour D1/D4 (46/60 de VAL_ID) ; 10 graines pour D1–D4, 3 pour D5 (variance ±0,06) ; futur inconnu dans les valeurs (les échecs par événement inévitable ne sont pas attribuables) ; classification de cause par heuristique (STOCK, MODE_LENT) ; R3 sur jeu ambigu ; R2 plafonnée par les états sans START prêt ; amendement 1 introduit après un pilote (m2\* durcit la règle, ne l'assouplit pas) ; D3 VAL_CAL limité à 20 instances/5 graines ; M_val a un budget de valeur de 5 000 évaluations/action, replié sur Teacher si non prouvé (non mesuré combien) ; aucun TEST.

## Reproduction
`mvn -o compile` puis, depuis la racine du worktree : `experiments/cogloop/diag/run.sh AuditMain 1 10 6` (D1), `HypoMain 2b 1 10` et `HypoMain 2 1 10` (D2), `DistractMain 2b FULL 1 10 VAL_ID 60 0,4,8,16,32 controls` / `DistractMain 2b NO_GATE 1 5 VAL_ID 60 0,4,8,16,32` / `DistractMain 2b FULL 1 5 VAL_CAL 20 0,16,32` (D3), `FirstLoss 2b 1 10 6` et `FirstLoss 2 1 10 6` (D4), `DiagTrain evalref 1 3`, `DiagTrain train NO_MEM TEACHER 1 3 nomem`, `DiagTrain train NO_MEM VAL 1 3 nomem_mval` (D5) ; agrégats : `python3 experiments/cogloop/diag/tools/analyze_d{1,2,3,4}.py`. Tests : `mvn -o test -Dtest='fr.rcrn.cogloop.**.*Test'` (126 verts).
