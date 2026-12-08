# PRÉENREGISTREMENT V21 — MLC-GEN : attribution positionnelle de l'échec de généralisation associative — 2026-12-06
Fait suite à `PROTOCOL_V21_MLCGEN.md` (préparation).
- **Déclaration** : un essai technique exploratoire a déjà été fait (graine 91, `mlcs/gendiag/tech_*`, 1 500 mises à jour) et ses résultats sont **connus** :
  - ABS (absolu appris) chute dès que la position finale dépasse 24, même avec 3 paires : 0,66 à L = 28 ;
  - OFF et NOPE généralisent à np 6–8 (≥ 0,97) ;
  - ABS en longueurs variables (VAR) atteint 0,89–0,95.
- Cette confirmation utilise des **graines neuves** (101–106) et des critères fixés ici. Code inchangé (`/tmp/icl-rel53`, contrôles 7/7).

## Conditions
ABS-BASE, OFF-BASE, NOPE-BASE, ABS-VAR × graines 101–106 ; 1 500 mises à jour ; objectif G1/M3. 24 exécutions locales.

## Critères (6 graines)
- **G1, généralisation hors distribution** : np 6, 7 et 8 (jamais vus) ≥ 0,90 chacun, dans ≥ 5/6 graines, pour au moins un mode. Rapporté par mode.
- **G2, attribution positionnelle** :
  - ABS-BASE, longueur seule L = 28 et L = 32 (3 paires) : moyenne ≤ 0,70 dans ≥ 5/6 graines ;
  - OFF-BASE et NOPE-BASE au même test : ≥ 0,90 dans ≥ 5/6 graines.
- **G3, pas de déficit propre au nombre de paires** : pour OFF et NOPE, np 8 ≥ np 5 − 0,05, en médiane.
- Descriptif :
  - distracteurs, distance clé–requête et décalage ;
  - stabilité au bruit des poids ;
  - ABS-VAR (longueurs variables sans décalage), qui ne résout que les positions effectivement vues pendant l'entraînement.
- **Limite** : l'objectif G1/M3 (décalages manuels) est utilisé pour obtenir des circuits rapidement. La généralisation de G0, sans objectif auxiliaire, n'est pas testée ici.
- **Rappel** : l'accélération n'est pas la généralisation. S2–S5 restent fermés tant que les critères de S1 appropriés ne sont pas satisfaits ; leur réouverture demandera une décision explicite.
