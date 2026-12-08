# PRÉENREGISTREMENT V21 — TREE-DEPTH : généralisation en profondeur de la composition récursive — 2026-12-06 (nuit)
Directive « Généralisation associative, segmentation neuronale et développement cumulatif », §5. Pilote exploratoire borné.
- Code : `fr.rcrn.icl.TreeDepth` (classes `/tmp/icl-rel56`, copie figée `/tmp/treedepth-classes-frozen`), contrôles 15/15 (`treedepth/selftest-treedepth.txt`).
- Instrument :
  - opérateur TREE de TREE-01 : lnc(Mlp(2D, 128, D)), constituants **fournis** (plongement appris par motif), lecture Linear(D, 6) ;
  - tâche : produit des effets dans le groupe à 6 éléments ;
  - lot 32, Adam lr 1e-3.
- Pas de segmentation : conformément à la directive, le problème n'est pas traité par la segmentation.

## Déclaration des essais techniques (monde 99, graines 1–2, résultats connus)
- `treedepth/tech_*`, `tech2_*`, `budget_*`.
- **Observation qui oriente les hypothèses.** Avec K ≤ 4 à l'entraînement (R4), l'exactitude à K = 16 est **plus basse pour les arbres peu profonds** (d = 4–5 : 0,58–0,67) que pour les peignes (d = 15 : 0,95).
- Le facteur candidat est la **charge bilatérale** b : le maximum, sur les nœuds internes, de min(|gauche|, |droite|). Il vaut 1 pour un peigne et K/2 pour un arbre équilibré. Les erreurs croissent avec b, pas avec d (tableau croisé, monde 99).
- Cela nuance l'interprétation « profondeur » de la phase 0 de SEG-05. Celle-ci reste en vigueur jusqu'au rapport : en pli gauche (profondeur maximale), SEG-05 était d'ailleurs déjà à 0,94–0,985.
- **Budget de la partie 2**, déterminé sur le monde 99 :
  - MIX@R6 n'apprend pas à 1 000 mises à jour (vu 0,21) ;
  - il est proche du plafond à 1 500 (vu 1,00, généralisation 0,94–0,99).
  - Les deux budgets sont retenus : 1 000 (apprentissage limité) et 1 500 (généralisation).

## Mondes et graines (confirmation)
Lexiques 31, 37, 41 × graines 1, 2, soit 6 exécutions par condition. Ces lexiques sont neufs pour cet instrument ; TREE-01 utilisait 17, 3 et 5.

## Partie 1 — distributions d'entraînement (tirage en ligne, 1 500 mises à jour)
- **R4** : K ≤ 4, coupure aléatoire, b ≤ 2, d ≤ 3.
- **R6** : K ≤ 6, coupure aléatoire, b ≤ 3, d ≤ 5.
- **S8** : K ≤ 8, profondeur ≤ 3, b ≤ 4.
- **B6** : K ≤ 6, arbres équilibrés seulement.
- **C6** : K ≤ 6, peigne gauche seulement, diversité minimale.
- **U6** : K ≤ 6, profondeur uniforme parmi les profondeurs réalisables.

### Évaluations, toutes hors entraînement pour K ≥ 7
- Grille (K ∈ {4, 6, 8, 12, 16}) × profondeur exacte d.
- Formes : équilibré, aléatoire, peigne gauche, peigne droit.
- Tableau croisé charge bilatérale × profondeur (K = 12/16).
- Même séquence sous des arbres de profondeurs différentes, avec cohérence entre profondeurs.
- Agrégats :
  - vu : K ≤ 6, d ≤ 5 ;
  - profond inédit : d ≥ 7 ;
  - long peu profond : K 12–16, d 4–5.

### Critères
- **TD1, la charge bilatérale plutôt que la profondeur (R4)**, dans ≥ 5/6 exécutions :
  - (a) à charge fixée b = 3–4, exactitude(d ≥ 9) − exactitude(d ≤ 5) ≥ −0,05 ;
  - **et** (b) exactitude(b ≥ 5) − exactitude(b = 2), toutes profondeurs confondues, ≤ −0,10.
- **TD2, diversité des parenthésages** : R6 − C6 ≥ +0,20 sur les agrégats « long peu profond » et « profond inédit », dans ≥ 5/6.
- **TD3, exposition à la charge bilatérale** : S8 − R4 ≥ +0,10 sur « long peu profond », dans ≥ 5/6.
- B6 et U6 sont descriptifs.

## Partie 2 — organisation développementale, à expériences IDENTIQUES
- Ensemble **fixe** d'items R6 (K ≤ 6, d ≤ 5) ; chaque item est vu exactement 4 fois. Les longueurs K ≥ 7, les profondeurs d ≥ 6 et les charges b ≥ 4 sont entièrement inédites.
- **Régimes** :
  - MIX : mélange ;
  - SEQk : tri strict par longueur, D1 de DEV-SEG ;
  - CUMk : cumulatif par longueur ; les items anciens restent présents jusqu'à la dernière étape ;
  - SEQd : tri strict par profondeur ;
  - CUMd : cumulatif par profondeur.
- **Budgets** : 1 000 et 1 500 mises à jour, donc respectivement 8 000 et 12 000 items distincts.

### Critères
- **TD4, l'organisation seule permet l'apprentissage (1 000)** : pour chaque régime x, x − MIX ≥ +0,30 sur l'agrégat « vu » dans ≥ 5/6 exécutions. Rapporté par régime.
- **TD5, l'organisation améliore la généralisation (1 500)** : x − MIX ≥ +0,05 sur « long peu profond » et sur « profond inédit », dans ≥ 5/6. Rapporté par régime.
- **Descriptif** :
  - le cumulatif comparé au séquentiel (CUMk − SEQk, CUMd − SEQd) ;
  - la conservation des items courts, mesurée par l'agrégat « vu » ;
  - le tableau croisé par régime.

## Limites déclarées
- Constituants fournis : TREE-DEPTH étudie l'opérateur, pas la découverte des unités.
- Le transfert à SEG-05, avec ses unités découvertes et l'état initial comme feuille, n'est pas testé ici.
