# REPORT V21 — GW-01, étape A (A2) : bras non évaluables

Préenregistrement : `PREREGISTRATION_V21_GW01.md` (sha256 vérifié avant lancement, seuils inchangés). Exploratoire. Dossier : `gw01/A2/` (18 journaux ; l'exécution `gw01/A/` interrompue est conservée sans donnée utilisable).
Exécution : 150 000 exemples, lot 32, lr 1e-3, 3 graines. 12 jobs en local (JDK 21.0.13), 6 sur un PC distant autorisé (G2 s2–s3, G1x3 s3 ; JDK 21.0.11 ; voir `gw01/A2/NOTE_EXECUTION_DISTANTE.txt`). Les journaux distants écrivent les décimales avec une virgule (locale) : seule la mise en forme diffère. Un premier lancement distant (enfant de la session SSH) a été tué à la fermeture de la session et n'a produit aucune donnée ; relancé détaché, jobs réaffectés sans doublon.

## Résultats (TRAIN_DIST final, cellules d'entraînement ; seuil d'évaluabilité 0,97)
| Bras | Params | Passes/cycles | s1 | s2 | s3 |
|---|---|---|---|---|---|
| G0 monolithe | 416k | 1 | 0,403 | 0,270 | 0,416 |
| G0x monolithe, poids liés | 416k | 3 | 0,345 | 0,197 | 0,223 |
| G1 communication directe | 407k | 2 | 0,167 | 0,161 | 0,176 |
| G1x3 | 407k | 3 | 0,156 | 0,161 | 0,165 |
| G2 espace de travail, accumulation | 459k | 2 | 0,157 | 0,161 | 0,176 |
| G3 espace de travail, compétitif | 442k | 2 | 0,176 | 0,176 | 0,165 |

Les cellules tenues (COMP) valent 0,16–0,27 : sans objet, aucun bras n'est évaluable. Le hasard vaut 1/6 = 0,167 (perte ≈ ln 6 = 1,79).

## Verdicts (règles préenregistrées)
- **Évaluabilité : aucun bras** (TRAIN ≥ 0,97 dans 0/3 graines pour les six bras). Les critères IID/COMP, S1 (signal d'espace de travail) et de collaboration (i)–(v) ne sont donc **pas évalués : non évaluable, pas réfuté**.
- **Étape B (G3x3, G4) : non déclenchée** (condition : G2 ou G3 évaluable).
- **Prolongation unique à 300k : non déclenchée** (condition : un bras avec TRAIN dans [0,50 ; 0,97) ; maximum observé 0,416).
- Les arguments d'arrêt sont ceux du préenregistrement ; aucun seuil modifié.

## Lecture (descriptive, non confirmatoire)
- Tous les bras à communication ou espace de travail (G1, G1x3, G2, G3) restent au hasard : perte ≈ 1,79 dès 60k exemples, jusqu'à 150k. Aucun apprentissage élémentaire n'est observé ; l'espace de travail n'est donc ni démontré ni réfuté, et la tâche n'a pas été résolue par aucune architecture.
- Seul le monolithe à une passe (G0) dépasse le hasard (0,27–0,42), proche des bornes d'information de la tâche sans le jeton d'opération (0,346) ; cela ressemble à l'usage d'une information partielle, pas à la composition. G0x (3 passes liées) fait moins bien.
- Hypothèses d'explication (non testées) : difficulté d'optimisation de la tâche à 2 cycles (signal de gradient initial nul tant que les sources ne sont pas corrélées à la cible), budget insuffisant, ou réglage inadapté des bras multi-systèmes. Il n'y a pas de preuve pour départager.
- Cette absence d'apprentissage est cohérente avec les observations antérieures du projet sur les tâches de composition (COMP2/COMP4) : tâches « à interaction pure » difficiles à amorcer sans signal intermédiaire.

## Suite possible (décision utilisateur ; rien n'est lancé)
Un diagnostic d'amorçage préenregistré séparé (par ex. supervision auxiliaire de f[s] et g[s], ou curriculum de difficulté) avant toute reprise de GW-01 ; ce serait un nouveau protocole, pas une modification du présent. REP-DIST-01 et ABS-01 restent non lancés.
