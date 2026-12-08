# Rapport v14 — oracle exact, cogd-*, 2 décembre 2026
Préenregistrement `docs/ARC3_V14_PREREGISTRATION_2026-12-02.md`, gel `addendum-freeze.md`, sortie brute `analyze-output.txt`, diagnostic `DIAGNOSIS_ORACLE_V13.md`, audit de langage `AUDIT_LANGUAGE_EXPRESSIVITY.md`. v12 et v13 restent figés (v13 invalide pour la question du goulot ; ses résultats descriptifs seuls). Rien n'est commité ni poussé.

## Instrument (validé avant les parties)
Oracle au niveau de l'objet, exact à 100 % (24 882/24 882) et couvrant 100 % des clics sur objets Key sur 4 graines fraîches ; abstention sur but/leurres/autres modules. En parties : exactitude 25 681/25 697 = 0,9994, ancrage 1,000, 1 545 plans X-oracle, **H-d confirmée : l'expérience est valide**.

## Résultats (16 environnements Key de cogd, 5 graines, 400 parties ; coût censuré = actions ÷ niveaux)
| Condition | Coût censuré | Actions/niveau résolu | Niveaux résolus | Parties non terminées |
|---|---|---|---|---|
| A (v9) | 127,1 | 127,6 | 99,5 % | 2 |
| D | 122,9 | 120,7 | 99,5 % | 2 |
| D-oracle | 88,9 | 92,4 | 98,9 % | 2 |
| X | 274,0 | 208,0 | 64,7 % | 47 |
| X-oracle | 11,1 | 11,1 | 100 % | 0 |
- **H-a confirmée** : D-oracle 0,70 × A, IC95 [−53,0 ; −23,9]. **H-b confirmée** : X-oracle 0,087 × A, IC [−133,2 ; −99,7]. **H-c réfutée** : X = 2,16 × A, IC [+117,6 ; +178,1], donc **pire** que A. **H-e réfutée** : X résout 3,55 niveaux contre 5,60 (A). La métrique v13 (actions par niveau résolu) masquait l'échec : 47 parties X non terminées ; le coût censuré le montre.
- Chaîne concept → décision (Xo, par partie) : 38,6 concepts activés, 19,3 plans déclenchés = exécutés = ayant ouvert la porte visée (0 plan cassé, 0 clic gaspillé), 5,6 niveaux avec plan réussi ; D-oracle : 0 plan, valeur épistémique seulement (4 251 prédictions positives, 6 406 négatives). X appris : 34 937 plans (437 par partie) pour 35 515 prédictions à 96 % de précision ; les plans appris n'ont pas de compteur de résultat (limite de mesure).
- Calcul : CPU/partie A 0, D 4,9 s, Do 3,7 s, X 6,1 s, Xo 1,4 s. Par tâche : même ordre partout (Xo ≪ Do < D ≈ A < X), Do ≈ A en tâche 02/12.

## Lecture (§9, sans conclusion plus forte que les données)
- L'oracle exact améliore significativement les deux exploitations : la connaissance exacte est **utilisable** par l'architecture. Priorité : l'**acquisition** des concepts. Ce n'est pas le plan qui est le goulot en v14 (il fonctionne à 100 % quand le concept est exact), contrairement à ce que v13, invalide, laissait croire.
- Réserves : (1) l'oracle porte **à la fois** le contenu (paires exactes) et le **contexte** (la main) : la différence avec les concepts appris ne sépare pas ces deux manques ; les schémas appris ne représentent aucun état de main. (2) Le plan oracle équivaut presque à donner la solution des paires (but exclu) : le gain de X-oracle (11 actions/niveau, proche de l'optimum 2p+1) mesure la capacité d'exécuter un concept exact, pas une compétence d'apprentissage. (3) D-oracle gagne 30 % seulement : la valeur épistémique est une pénalité sur les portes prédites inertes ; le maillon « prédiction → sous-but » est faible dans l'exploitation actuelle (explication non testée pour la partie du gain manquante). (4) X appris dégrade fortement : un plan guidé par un concept appris imparfait coûte des pénalités (cogd punit les mauvaises paires) ; **hypothèse** (non vérifiée) : plans répétés sur de mauvaises paires à chaque vie. 
- Expérience v13 sur cogc : les 1 545 plans d'oracle ne donnaient aucun gain parce que l'oracle était faux et sans main ; ce n'est pas comparable à v14.

## Déficits identifiés (hiérarchie provisoire)
1. Acquisition : les concepts appris ne sont ni utiles ni sûrs sous plan (X < A) ; manque du contexte d'état et de l'égalité d'attribut (audit de langage).
2. Exploitation : correcte pour un plan exact, faible pour la valeur épistémique (D-oracle −30 % seulement).
3. Garde-fou : un concept appris non fiable ne devrait pas déclencher de plan sans vérification (aucun mécanisme actuel ; X dégrade).

## Expérience minimale suivante (proposée, non préenregistrée)
Plan factoriel pour séparer contenu et contexte : oracle sans contexte de main (paires exactes, sémantique « historique » de v12) contre oracle avec contexte, contre appris avec contexte oracle ; mêmes 16 environnements, 5 graines, mêmes seuils. Si l'oracle sans contexte reste proche de l'appris, le manque principal est le contexte (état transitoire) ; sinon le contenu des paires. À préenregistrer avant exécution.

## Limites
Tous les environnements sont du split de développement du générateur et de famille Key (mécanisme monotone par paire) ; aucune généralisation inter-familles testée ; phases 1–4 (composition, conditions de validité découvertes, causalité par intervention) toujours non réalisées ; pas de phase 5 ni d'ARC-AGI-3.
