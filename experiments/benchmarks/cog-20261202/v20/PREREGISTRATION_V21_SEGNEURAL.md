# PRÉENREGISTREMENT V21 — SEG-NEURAL : proposition neuronale des unités intégrée à SEG-05 — 2026-12-06 (nuit)
Directive « Généralisation associative, segmentation neuronale et développement cumulatif », §3 et §4. Pilote borné, exploratoire.
- Code : `fr.rcrn.icl.Seg07` (classes `/tmp/icl-rel55`, copie figée `/tmp/seg07-classes-frozen`), contrôles 13/13 (`segneural/selftest-seg07.txt`).
- Monde, modèle, sélection, fusion, subdivision, révision et modification : `Seg05`/`Seg06` **inchangés** (mêmes réglages que `PREREGISTRATION_V21_SEG05.md`).
- Lexiques **neufs** (31, 37, 41, 43, 47, 53 ; initialisations 1–6). Ils ne recouvrent pas les lexiques 3, 5 et 17 de SEG-05, ni le lexique 61 des contrôles.

## Bras (budget de candidats N = 60 pour tous)
- **N0** : aléatoire, longueurs appariées à N1.
- **N0n** : aléatoire, longueurs appariées à N2 ; contrôle de la distribution de longueurs, en sélection unique seulement.
- **N1** : statistique symbolique (variété d'accesseurs).
- **N2** : neuronale.
  - Modèles de langage avant et arrière sur les lettres, 1 500 mises à jour chacun, sans frontières fournies.
  - Règle de découpage **conçue** : pic de surprise, q = 0,65 fixé dans `PREPARATION_V21_NEURALPROP.md`.
  - **Découverte autonome, mécanisme conçu.**
- **N3** : décision de découpage **apprise**.
  - Politique de coupure sur caractéristiques de surprise, entraînée par REINFORCE.
  - Récompense : cohérence d'exécution des fragments de 2–8 lettres. Les requêtes sont comptées.
  - **Test technique seulement** (lexiques 31, 37, 41 ; 400 mises à jour de politique), sans décision.
  - Si N3 devait entrer dans un pilote, ce serait sous un préenregistrement séparé.
- **Calendrier**, identique à SEG-05 :
  - `single` : 2 rondes d'abandon, validation 400 par ronde ;
  - `reorg` : 5 rondes avec toutes les opérations, validation 160 par ronde ;
  - 3 000 mises à jour.
- **Exécutions** : N0, N1, N2 × {single, reorg} × 6 lexiques, plus N0n single × 6, soit 42.

## Critères (fixés avant toute exécution du pilote)
- **SN1, non-infériorité de N2 sous réorganisation** :
  - N2_reorg − N1_reorg ≥ −0,03 en moyenne sur T3_BUDGET8 et sur l'exactitude moyenne K1–4 (parenthésage aléatoire) ;
  - **et** N2_reorg conserve ≥ 13/15 vrais mots actifs dans ≥ 5/6 lexiques.
- **SN2, apport de la proposition neuronale sans opérations constructives** :
  - N2_single − N0_single ≥ +0,10 en moyenne sur T3_BUDGET8, positif dans ≥ 5/6 lexiques ;
  - **et** N2_single − N0n_single ≥ +0,10 en moyenne. Cela exclut un effet de la seule distribution de longueurs.
- **SN3, précision des propositions** : la précision « unité valide » (mot exact **ou** regroupement de mots entiers) des propositions initiales vérifie N2 − N0 ≥ 0,30 dans ≥ 5/6 lexiques.

## Mesures descriptives (§4)
- **Propositions** : couverture des vrais mots, précision (mots exacts, regroupements, fragments), longueurs, coûts (secondes, mises à jour des modèles de langage, requêtes de validation et d'expérience).
- **Bibliothèque finale** : catégories fonctionnelles.
- **Utilité et réutilisation** : T3_BUDGET8, ACC_K, profondeur, T1 K2/K3, compositions inédites, substitution par une variante de même effet ou par un ressemblant d'effet différent.
- **Après expérience** : nouvelles réalisations, puis nouveau lexique (lexique + 500, 200 flux), où l'on compare N1, N0, N2 entraîné de zéro et N2 transféré (+300 mises à jour). Le nouveau lexique est évalué au niveau de la proposition seulement.
- **Changement du monde** : mêmes mesures que SEG-05 phase 1.

## Distinction déclarée
- N2 découvre des unités sans frontières fournies, mais sa règle de découpage est conçue.
- N3 apprend la décision de découpage à partir de la cohérence d'exécution. C'est l'apprentissage du **mécanisme** de découverte, testé techniquement ici.
- Les opérations de réorganisation restent symboliques, et leur décision repose sur l'utilité mesurée par le réseau.
