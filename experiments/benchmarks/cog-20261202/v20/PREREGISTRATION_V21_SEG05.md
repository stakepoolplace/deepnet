# PRÉENREGISTREMENT V21 — SEG-05 phase 1 : sélection unique vs sélection itérée vs réorganisation des unités — 2026-12-06
Directive « Réorganisation développementale… » §1–§2. Rédigé après la phase 0 (`REPORT_V21_SEG05_PHASE0.md`) et **avant** toute exécution de phase 1, hormis un essai de fumée (RAND_reorg, 600 mises à jour, monde 7, non analysé).
- Code `fr.rcrn.icl.Seg06` (`Seg05` inchangé). Classes `/tmp/icl-rel51` + `/tmp/icl-rel49` + `/tmp/icl-rel47`.
- Contrôles 12/12 (`seg05/selftest-seg06.txt`).

## Opérations (aucune frontière vraie fournie : flux, expériences d'exécution et pertes)
Chaque ronde utilise des expériences **fraîches et indépendantes** (graines distinctes par ronde).
- **Garder / abandonner** : utilité (retrait de l'unité puis redécoupage, perte T1 + T2) ≤ 0 → abandon. **Toutes les unités actives** sont réévaluées à chaque ronde, y compris celles déjà validées (remise en question). Le nombre d'unités déjà validées puis abandonnées est rapporté.
- **Fusionner** : jusqu'à 8 paires d'unités adjacentes fréquentes (≥ 5 occurrences sur 300 flux, découpage propre) deviennent des unités candidates, jugées aux rondes suivantes.
- **Subdiviser** : l'expérience compare la conséquence en contexte à l'application isolée (appliquer le préfixe, puis l'unité seule). Si au moins 25 % des occurrences d'une unité sont incohérentes (≥ 4 occurrences), toutes ses coupes sont proposées. L'original reste jugé par son utilité.
- **Réviser le domaine** : les mêmes unités sont restreintes aux contextes (unité précédente) où elles sont cohérentes.
- **Modifier la représentation** : si la prédiction isolée diffère de la conséquence observée (6 états), le plongement est réinitialisé puis réappris.
- Toutes les requêtes d'expérience sont comptées.

## Conditions (3 000 mises à jour ; 60 candidats initiaux)
- Proposition **STAT** (variété d'accesseurs, référence forte) ou **RAND** (candidats aléatoires appariés en longueur, cas où la proposition est déficiente).
- **single** : 2 rondes d'abandon, VAL 400 par ronde, comme SEG-04 S2/S3.
- **iter** : 5 rondes d'abandon, VAL 160 par ronde.
- **reorg** : 5 rondes avec toutes les opérations, VAL 160 par ronde.
- **Budget de validation égal** (800 expériences) et mises à jour égales. Le coût supplémentaire des expériences de réorganisation est rapporté, non apparié.
- Unités (initialisation, monde) : (1, 17), (2, 3), (3, 5), comme P1 de SEG-04. 6 conditions × 3 = 18 exécutions.

## Mesures (sensibles à la segmentation, phase 0)
- Vrais mots actifs ; F1 des frontières ; unités par mot.
- T3 à budget 8 ; substitution.
- Exactitude à K exact 1–4 pour les 3 parenthésages. K 6, 8 et 10 et la ventilation par profondeur d'arbre sont descriptives.
- Nouvelles réalisations ; coûts.
- **Changement du monde** : après l'entraînement, 3 motifs changent d'effet, puis 900 mises à jour avec 3 rondes. Le bras single ne fait qu'une ronde finale.
  - Conservation des unités non touchées (actives et fonctionnellement correctes).
  - Unités touchées conservées ou corrigées.
  - K3 avant et après adaptation.
  - L'oracle (connaissance des motifs changés) ne sert qu'à la mesure.

## Critères
- **R1, réorganisation sur proposition déficiente** (RAND_reorg vs RAND_single) : vrais mots actifs +3 au moins, et T3_BUDGET8 Δ ≥ 0,15, séparés dans les 3 unités.
- **R2, non-régression sur la référence forte** (STAT_reorg vs STAT_single) : T3_BUDGET8 et exactitude moyenne K1–4 (aléatoire) ≥ STAT_single − 0,03 dans les 3 unités.
- **R3, itération à budget égal** (STAT_iter vs STAT_single, et RAND_iter vs RAND_single) : T3_BUDGET8 Δ ≥ 0,10, séparés.
- **R4, conservation et remise en question au changement du monde** (reorg) : unités non touchées correctes conservées ≥ 90 % de celles qui étaient correctes avant ; unités touchées conservées puis correctes, ou abandonnées, ≥ 80 %.
- Bras single comme référence descriptive.
- **Interprétation** : la proposition RAND reste aléatoire. Un succès en R1 signifierait que la réorganisation **construit** des unités absentes des propositions à partir de leurs conséquences fonctionnelles, non qu'un réseau découvre les unités de façon autonome. La fusion et la subdivision sont des opérations symboliques ; la décision repose sur l'utilité mesurée par le réseau.

## Arrêts
- Pilote borné à 18 exécutions. Pas de réglage des seuils (8 fusions, 25 %, 5 rondes) sur les résultats.
- Si R1 et R3 échouent, la réorganisation n'est pas étendue à d'autres mondes sans nouvelle hypothèse.
