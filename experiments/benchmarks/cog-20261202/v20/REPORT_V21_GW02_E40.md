# REPORT V21 — GW-02 diagnostic E1b à 40 000 exemples — 2026-12-06
Protocole : `PREREGISTRATION_V21_GW02_E1B40K.md` (gel `freeze-gw02-e40.txt`). Journaux : `gw02/E40/`. Résultat historique à 20 000 (G3/E1b graine 1 : 0,883) conservé.
| Exécution | Statut | TRAIN à 40 000 |
|---|---|---|
| G3/E1b graine 1 | **prolongation** de la trajectoire historique (mêmes 20 000 premiers exemples ; 0,883 → 0,920 à 24 000 → 0,917) | **0,909** |
| G3/E1b graine 2 | réplication indépendante | **0,902** |
| G3/E1b graine 3 | réplication indépendante | **1,000** |
| G0/E1b graine 2 | référence | 1,000 |
| G3/E1a graine 2 | référence élémentaire | 1,000 |
| G3/E1c graine 2 | référence élémentaire | 1,000 |
Critères figés : « E1b apprise par G3 » = TRAIN ≥ 0,97 à 40 000. Prolongation seule (graine 1) : **non** (0,909 ; la courbe plafonne vers 0,92 depuis 24 000, pas une simple lenteur) ; réplication : **1 graine sur 3** atteint 0,97 (< 2/3). Lecture : G3 apprend E1b de façon **non fiable** (une initialisation sur trois), alors que G0 l'apprend (1,000 dès 8 000 exemples) et que G3 apprend E1a et E1c. Le gradient de la branche B reste élevé (≈ 1,3–1,5) pendant le plateau : indice d'un conflit/lenteur d'optimisation à ne pas sur-interpréter (une seule exécution par cellule). **Les comparaisons de collaboration de l'étape 1 ne sont donc pas évaluables pour G3 dans la configuration actuelle** ; les 14 exécutions de l'étape 1 NE sont PAS lancées. Pistes à préenregistrer séparément si souhaité : autre taux d'apprentissage pour G3, régime AUX/CURR sur E1b seul, ou initialisation (3 graines supplémentaires).
