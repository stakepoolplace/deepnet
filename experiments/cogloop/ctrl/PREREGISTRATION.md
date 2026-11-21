# Pré-enregistrement — MVP 2 « maintenir l'objectif et apprendre les mises à jour du contexte » (`fr.rcrn.cogloop.bridge`, `fr.rcrn.cogloop.ctrl`)

Date : 2026-11-21. Branche `cog-ctrl` (worktree `/home/eric/git/deepnet-cog-ctrl`). Commité AVANT tout entraînement d'un modèle du MVP 2 (aucun
modèle n'a été entraîné ; seuls ont été exécutés : tests de gradients par différences finies sur poids aléatoires, chronométrage avant/arrière sur poids
aléatoires, collecte de données expertes). Aucun seuil ne sera modifié après observation ; tout écart = amendement daté. CEST-15 inchangé. Rien n'est poussé.
Contexte : `env/REPORT.md` (contrôles : glouton 65 %, recherche 100/300/1000/5000 évaluations = 69/80/89/94 %, plafond 97 % au TEST) ; un mécanisme
ne gagne sa place que s'il bat ces contrôles à budget comparable.

## 1. Question
Un contrôleur récurrent APPRIS, dont l'état entier provient d'une mémoire structurée (`CognitiveState`) alimentée par le flux d'événements, peut-il
(a) réussir les épisodes du TEST (structures inédites, plus grandes) face au glouton et à la recherche à budget comparable, (b) laisser un changement de
but modifier les décisions pertinentes sans effacer la connaissance valide, (c) montrer que le vecteur d'objectif et le gate de mémoire de travail
« gagnent leur place » par ablation ?

## 2. Pont (`bridge`)
`EventBridge` : chaque événement observé → un FAIT horodaté (`EventCodec`, codec réversible, numéro de séquence pour éviter la fusion de doublons) ;
`GOAL_CHANGE` REMPLACE le but actif (`setGoal`, cible = tâches de l'objectif) sans retirer de fait ; `RESOURCE_DOWN/UP` = contrainte ajoutée/retirée ;
une annulation retire la tâche du but. `StateReader` reconstruit une `StateView` UNIQUEMENT depuis les faits + le but actif + l'énoncé. Le pont ne lit ni
`Observation.state()` ni `legalActions()`. Tests : vue reconstruite = état exact sur des épisodes complets, rétention, contraintes, intégrité, limites.

## 3. Contrôleur (`ctrl`) — architecture et hyperparamètres GELÉS
- Entrée par pas (`Step`) : par tâche 21 colonnes = faits bruts (terminé, void, en cours, restant, but, retard, mode en cours) + spécification de l'énoncé
  (durées/demandes des 2 modes, consommations/productions) ; global 30 colonnes (temps, échéance, capacités, usages, restaurations, stocks, surcharge, nouveau
  tick, comptes d'événements par type, dernière action, dernier rejet, nombre de buts) ; relations brutes = graphe des prérequis de l'énoncé (matrices
  d'adjacence prédécesseurs/successeurs). INTERDIT et absent : « prérequis satisfaits », « tâche prête », « nécessaire », fermeture de l'objectif, distance au
  but, plan, chemin critique, `legalActions()` (qui encode PREREQ/CAPACITY/STOCK : écarté), identifiants/noms (le réseau ne voit jamais un nom).
- Masque = actions syntaxiquement bien formées seulement : START(i,m) si le mode m existe ; ABORT(i) si i est observée en cours ; WAIT ; plus une mémoire des
  rejets OBSERVÉS (une action rejetée est masquée jusqu'au prochain changement d'état observé : anti-boucle, sans cause du rejet).
- Réseau : d=32, hidden=48, K=8 tours de propagation de messages (sommes sur prédécesseurs et successeurs, poids partagés, résidu + LayerNorm), S=4 emplacements
  de mémoire de travail (lecture par attention, écriture avec GATE appris par emplacement g_k = σ(w·[M_k; s'; c]), M_k' = g_k M_k + (1−g_k) c),
  état récurrent s : `ctrlInit` (Mlp) puis `ctrlUpdate` (Linear 2d→d) — classes RCRN réutilisées. Routage d'opération : `SkillActivationNetwork` sur un
  `SkillRegistry` de 7 opérations {start, abort, wait, read_memory, propose_hypothesis, update_context, terminate}. ~33 k paramètres.
- Opérations : seules start/abort/wait ont une supervision (le solveur ne fournit d'étiquette que pour elles). DÉCLARÉ D'AVANCE : read_memory (attention sur la
  mémoire de travail), update_context (écriture gatée) et propose_hypothesis (tête « START(i,m) serait accepté », supervisée par l'exécuteur à l'entraînement
  seulement) sont exécutées À CHAQUE PAS, pas choisies discrètement ; terminate n'a pas d'objet (l'épisode se termine seul au succès). Elles sont enregistrées
  mais masquées. Le choix discret d'opérations internes n'est donc PAS appris dans ce MVP (pas de source d'étiquettes) ; ce qui est appris : routage
  start/abort/wait, pointeurs, hypothèse, gate.
- `ContextStack` : limites et intégrité des mises à jour de contexte décidées par le gate (si min_k g_k < 0,5 : empiler, ou dépiler+empiler à profondeur
  maximale S+1 ; sinon `keep`) ; il ne rebranche pas sur la décision. `CognitiveState.propose/verify` : l'action START choisie est consignée comme hypothèse
  « startable » et vérifiée par les FAITS observés (accusé = VERIFIED, rejet = REFUTED) ; jamais source de décision.
- Politique d'inférence : argmax déterministe sur les logits non masqués ; 1 passage avant par décision ; wrapper `Blind` (state() = null, legalActions lève).

## 4. Bras (même budget, mêmes données, mêmes hyperparamètres ; seul l'interrupteur change)
FULL ; NO_GOAL (drapeau de but des nœuds, vecteur d'objectif et nombre de buts mis à zéro) ; NO_GATE (g_k = 0,5 constant, sans paramètre de gate).

## 5. Entraînement (identique entre bras)
Données : TRAIN (200, 4–7 tâches nécessaires) + EXTRA (300 variantes structurelles d'entraînement, tailles 8–12 nécessaires, familles CHAIN_FORK/LAYERED/DIAMOND,
graine 4004, signatures disjointes de TRAIN/VAL/TEST ; justification : les résultats RCRN (RELATIONAL_RELIABILITY_REPORT) montrent que la supervision de variantes
structurelles fiabilise la relation, et l'écart de taille 7→18–21 est le risque principal ; l'exemption d'anonymisation des jetons objectif/prédicat est sans objet :
aucun jeton/identifiant n'est vu par le réseau). VAL_ID/VAL_CAL/TEST jamais utilisés pour l'entraînement ni la sélection (instantané FINAL, aucune sélection de graine).
Étiquettes (entraînement SEULEMENT) : solveur exact EN LIGNE (futur inconnu), budget 20 000 évaluations, depuis l'état visité ; cible = distribution uniforme sur les actions du
plan exact à l'instant courant (WAIT sinon) ; pas sans plan = non étiquetés (8 %). Perte : entropie croisée douce + 0,3 × BCE de l'hypothèse (cibles = exécuteur).
Phase 0 : 10 époques sur les épisodes experts (le solveur agit). Correctif d'exposition DAgger (pré-enregistré) : 2 tours ; chaque tour = 120 épisodes de la
POLITIQUE courante (argmax) sur des instances d'entraînement tirées au hasard (≤ 120 pas), étiquetés par le solveur depuis les états visités, ajoutés au jeu, puis 5 époques
sur l'ensemble agrégé. Adam, lr 2e-3 (phase 0) puis 1e-3, lot de 4 épisodes, norme de gradient ≤ 1, rétropropagation complète à travers l'épisode. Graines 1–5 (poids ET ordre) ;
extension aux graines 6–10 si les 5 premières (entraînement + évaluation) coûtent < 4 h de temps mural, même protocole, verdict sur les 10.

## 6. Évaluation
Exécution LIBRE (aucune étiquette, aucun plan en entrée) sur VAL_ID (60), VAL_CAL (40), puis TEST final (100 : 50 TAILLE, 50 FORME inédite ; cellule calibrée n=18, marge 0,05).
Contrôles recalculés dans le même harnais (GREEDY, SEARCH_B100/300/1000/5000). Métriques : succès (Wilson sur épisodes poolés ; l'unité statistique des critères est la GRAINE),
respect des contraintes (succès sans rejet), rejets moyens, coût (actions START+ABORT), récupération (succès | ≥1 interruption), succès | changement d'objectif, succès | aucun événement,
TAILLE vs FORME, variance entre graines (écart-type, min–max). Vérificateur : 0 incohérence exécuteur/vérificateur indépendant.
ÉQUIVALENCE DE BUDGET : 1 passage avant du réseau = 1 évaluation d'exécuteur (comptage nominal) ; passages/épisode = décisions (rejets inclus). Comparaison obligatoire à SEARCH_B100 et
SEARCH_B300 (évaluations moyennes ≈ 84 et ≈ 219 au TEST) ; la comparaison n'est dite « à budget comparable » que si passages moyens ≤ 1,25 × évaluations moyennes du comparateur ; sinon
elle est déclarée non comparable. Le temps CPU mesuré (réseau vs recherche, 40 épisodes TEST, 1 fil) est rapporté en plus, sans seuil : un passage avant coûte beaucoup plus qu'une évaluation
d'exécuteur, ce qui est une limite de l'équivalence nominale, pas un détail.

## 7. Critères chiffrés (S_X = moyenne sur graines du taux de succès TEST ; « ≥ 4/5 graines » = au moins 80 % des graines)
Références TEST du MVP 0 (reproduites dans le même harnais) : glouton 0,65 ; B100 0,69 ; B300 0,80 ; B1000 0,89.
- A1 apprentissage non trivial : S_FULL ≥ 0,30.
- A2 bat le glouton : S_FULL ≥ 0,70 ET ≥ 4/5 graines > 0,65.
- A3 bat la recherche B100 à budget comparable : S_FULL ≥ 0,74 ET ≥ 4/5 graines > 0,69 (+ condition de budget §6).
- A4 bat la recherche B300 à budget comparable : S_FULL ≥ 0,85 ET ≥ 4/5 graines > 0,80 (+ condition de budget).
- A5 respect des contraintes : parmi les succès, ≥ 80 % sans aucun rejet (moyenne sur graines).
- A6 récupération après interruption : succès | interruption ≥ celui du glouton (même run) − 0,02.
- A7 transfert : succès FORME ≥ succès TAILLE − 0,15.
- B1 changement de but (paires contrefactuelles appariées sur TEST : même historique, même état, but modifié par DROP ou ADD ; « exigeante » = les ensembles d'actions du solveur
  sous les deux buts sont DISJOINTS ; « contrôle » = ensembles identiques) : sur paires exigeantes, taux de « l'action change » ≥ 0,70 ET taux « les deux actions dans l'ensemble du solveur correspondant » ≥ 0,50
  ET (FULL − NO_GOAL) ≥ 0,25 sur ce dernier taux.
- B2 stabilité : sur paires de contrôle, l'action est inchangée ≥ 0,70.
- B3 rétention : (i) faits perdus = 0 dans tous les épisodes (dur) ; (ii) taux de rejets ALREADY_DONE par décision après le 1er changement de but ≤ 1,5 × le taux avant + 0,01.
- C1 le vecteur d'objectif gagne sa place : S_NO_GOAL ≤ S_FULL − 0,15.
- C2 le gate gagne sa place : S_FULL − S_NO_GATE ≥ +0,03 ET FULL > NO_GATE sur ≥ 4/5 graines appariées. PRÉDICTION déclarée d'avance : l'état est déjà markovien via le flux ; on s'attend à C2 NON tenue.
  Diagnostic rapporté : valeurs moyennes du gate, nombre de mises à jour de contexte, fraction de pas avec min_k g_k < 0,5.
- D séparation : tests verts (non-fuite : aucune importation exécuteur/solveur/légalité dans les classes d'inférence ; Blind ; masque bien formé) ; 0 incohérence vérificateur ; hypothèses vérifiées rapportées (exactitude = VERIFIED/(VERIFIED+REFUTED)).
Verdicts : « MVP 2 validé » ssi A1, A2, A5, B1, B2, B3, C1 et D tiennent. « Le contrôleur gagne sa place face à la recherche » ssi A3 (au moins) tient. Sinon : résultat négatif, rapporté comme tel,
avec le plus haut échelon atteint (A1 < A2 < A3 < A4). Toute hypothèse non tenue est écrite « non tenue ».

## 8. Limites connues d'avance
Un seul domaine d'ordonnancement ; l'étiquette est un solveur en ligne tronqué (20 000 évaluations) ; l'état est markovien via le flux (le gate a peu à gagner, voir C2) ; opérations internes non
sélectionnées discrètement (§3) ; mémoire de travail = vecteurs latents, non interprétée ; BPTT complet sur épisodes courts ; équivalence de budget nominale ; 5 graines ; le test contrefactuel n'utilise que
des changements de but synthétiques injectés dans le flux (pas des changements naturels du scénario) ; les paires viennent de trajectoires de l'expert (rejeu forcé), pas de la politique.

## 9. Reproduction
```
mvn -o test -Dtest='fr.rcrn.cogloop.**.*Test'
mkdir -p /tmp/ctrlrun && rm -rf /tmp/ctrlrun/classes && cp -r target/classes /tmp/ctrlrun/classes ; CP="/tmp/ctrlrun/classes:$(cat /home/eric/.claude/jobs/9cba98b1/tmp/cp.txt)"
flock -w 43200 /tmp/deepnet-heavy.lock java -Xmx6g -XX:ActiveProcessorCount=3 -cp "$CP" fr.rcrn.cogloop.ctrl.CtrlMain train ALL 1 5
flock -w 43200 /tmp/deepnet-heavy.lock java -Xmx6g -XX:ActiveProcessorCount=3 -cp "$CP" fr.rcrn.cogloop.ctrl.CtrlMain eval ALL 1 5
flock -w 43200 /tmp/deepnet-heavy.lock java -Xmx6g -XX:ActiveProcessorCount=3 -cp "$CP" fr.rcrn.cogloop.ctrl.CtrlMain analyze ALL 1 5
```
## 10. Amendements
### Amendement 1 (2026-11-21) — correction d'un BUG d'étiquetage, avant tout résultat d'évaluation
Un premier lancement d'entraînement (arrêté après 3 époques du bras FULL graine 1, journal supprimé, aucun modèle sauvegardé, aucune évaluation) a montré une perte moyenne de ≈ 161 : le solveur
étiquetait comme cibles des actions simultanées du plan prises dans l'ordre des indices et non dans l'ordre du plan (un démarrage placé avant l'abandon qui le rend possible était rejeté par l'exécuteur, puis
masqué par la mémoire des rejets, mais restait cible : masse sur une action masquée = perte ≈ 10^4, gradient écrasé par le clipping). Correction : la cible = actions du plan à l'instant courant EXÉCUTABLES maintenant
(abandon toujours ; démarrage accepté par l'exécuteur — usage d'entraînement seulement), non masquées ; l'action de l'expert = la première de ces actions dans l'ORDRE DU PLAN ; WAIT si aucune. Aucun hyperparamètre,
seuil ou critère n'est modifié ; l'entraînement est relancé de zéro. Vérifié sur 40 instances EXTRA : 0 cible sur action masquée (20/1251 avant).

### Amendement 2 (2026-11-21) — robustesse du harnais, avant tout résultat TEST
Entraînement des 15 modèles (graines 1–5) terminé ; l'évaluation a levé `limite de faits atteinte (4096)` (limite de ressources de CognitiveState) sur un épisode VAL_CAL où une politique boucle en rejets : le harnais s'arrêtait.
Correction d'infrastructure : `CtrlAgent` attrape cette exception (intégrité prioritaire), consigne `resourceExhausted` et répond WAIT jusqu'à la fin (épisode = échec naturel par l'échéance). Aucun critère, seuil ni poids modifié ;
les graines 1–5 sont réévaluées en entier. Transparence : les résultats VAL_ID et une partie de VAL_CAL des graines 1–5 avaient été imprimés avant ce plantage (VAL_ID : succès 0,47–0,80 selon bras/graine) ; ils ne guident aucune décision. L'extension graines 6–10
(règle < 4 h tenue : 5 graines = 45 min d'entraînement) est lancée avec les classes d'avant l'amendement 2 (même poids/protocole : seul diffère le traitement de la limite de ressources à l'évaluation).
