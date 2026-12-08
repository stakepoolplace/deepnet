# PROTOCOLE (préparation) V21 — MLC-GEN : généralisation associative au-delà des longueurs d'entraînement — 2026-12-06
Directive « Réorganisation développementale… » §9. Diagnostic **séparé** des travaux sur l'accélération (G0–G4). S2–S5 restent fermés.
- Code `fr.rcrn.icl.MlcGen` (classes `/tmp/icl-rel53`), contrôles 7/7 (`mlcs/gendiag/selftest-mlcgen.txt`).

## Constat motivant (lecture du code, avant tout essai)
- `MlcS1Rep.Mod` utilise un **plongement de position absolu appris** (MAXLEN 64).
- À l'entraînement (np 2–5, format simple), la plus grande position est 23. Les positions 24–31, utilisées par np 6–7, ne reçoivent **jamais** de gradient : leurs plongements restent à l'initialisation aléatoire.
- L'échec à np 6–7 de tous les bras peut donc venir des positions inédites, et pas du nombre de paires. C'est l'hypothèse principale à tester ; elle n'est pas présumée.

## Facteurs séparés (évaluation, chacun varié seul autour de np 4)
- Nombre de paires (1–8).
- Distracteurs : SEP après chaque paire, 0–3.
- Distance clé–requête : SEP avant QRY, 0–16.
- **Décalage de position de départ** (longueur inchangée).
- **Longueur seule** : np 3 et remplissage, de sorte que les positions finales vont de 24 à 40 avec 3 paires.
- Stabilité du circuit : bruit relatif sur les poids.
- Encodage positionnel : ABS (absolu appris), OFF (absolu avec décalage aléatoire de départ à l'entraînement, toutes les positions entraînées), NOPE (sans plongement de position).
- Entraînement : BASE (np 2–5) ou VAR (longueurs variables : distracteurs 0–2, remplissage 0–6).
- **np 6–8 ne sont jamais vus** à l'entraînement, quel que soit le régime.

## Prédictions discriminantes
- **Défaut positionnel** : ABS échoue à positions finales ≥ 24 même avec 3 paires (longueur seule) et sous décalage. OFF et NOPE ne chutent pas sur ces deux tests.
- **Défaut de nombre de paires** : à longueur égale, les échecs croissent avec np, y compris pour OFF ou NOPE.
- **Distracteurs ou distance** : chute avec d ou f à np fixe, indépendante du mode de position.

## Essai technique (1 graine, 91, 1 500 mises à jour, objectif G1/M3 ; exploratoire)
- Fichiers : `mlcs/gendiag/tech_*`.
- Il vérifie seulement que l'instrument est opérant ; il **n'est pas** une mesure. Le protocole confirmatoire utilisera d'autres graines (101–106), sera préenregistré séparément et portera les critères suivants.
  - Généralisation à np 6–8 ≥ 0,90 pour au moins un mode, dans ≥ 5/6 graines.
  - Attribution positionnelle si ABS(longueur seule, L ≥ 28) ≤ 0,6 alors que OFF ≥ 0,9.
- L'accélération n'entre pas dans ces critères.
