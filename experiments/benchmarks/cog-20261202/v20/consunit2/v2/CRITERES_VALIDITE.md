# CONS-UNIT2 v2 — critères de validité de l'instrument, fixés AVANT toute exécution de validité (2026-12-07)
Directive « V21 — Première validation expérimentale de HCMT… », §12. Instrument `fr.rcrn.icl.Seg10` (monde W″).
Rédigé avant le moindre entraînement sur W″ ; aucune modification après observation (seuls des addenda déclarés).

Nomenclature : les conditions de CONS-UNIT2 sont nommées **K0–K4** pour éviter toute confusion avec les partitions réservées **C1–C4** (non utilisées ici).
- K0 adaptation neuronale complète sans réorganisation (unités + opérateur) ;
- K1 adaptation avec opérateur figé (contrôle diagnostique) ;
- K2 réorganisation structurelle (détection sans oracle + révision ; seules les unités signalées/créées apprennent ; opérateur figé) ;
- K3 adaptation + réorganisation (détection + révision ; tout plastique) ;
- K4 oracle de réorganisation (bibliothèque de W″ installée ; tout plastique, comme K0/K3) ; K4f : même oracle, plasticité de K2 (opérateur figé, unités nouvelles seules).

Budgets d'adaptation identiques entre conditions : B ∈ {300, 900, 2 700} mises à jour (3 rondes de B/3 ; lot 32 T1 + 16 T2 ; lr 1e-3).
Densité d'événements à l'entraînement inchangée par rapport à Seg09 (50 % de flux avec événement injecté) : aucune réduction de données pour faire échouer K0.

## Validité (contrôle borné : lexiques 31, 37, 41 ; initialisation 1 ; K0, K1, K4, K4f ; courbes jusqu'à 2 700)
Pour chaque type t ∈ {a, b, c, d} et chaque budget B :
- **V1 résolubilité absolue** : K4(t, B) ≥ 0,95 dans 3/3 lexiques pour B ≥ 900, et K4(« aucun », B) ≥ 0,95.
- **V2 écart** : K4(t, B) − K0(t, B) ≥ 0,10 dans ≥ 2/3 lexiques.
- **V3 coût (complémentaire)** : nombre de mises à jour pour que K4 atteigne 0,90 sur t ≤ la moitié de celui de K0 (K0 qui n'atteint pas 0,90 en 2 700 compte comme > 2 700) dans ≥ 2/3 lexiques.
- **V4 conservation de la référence** : K0(« aucun », B) ≥ 0,90 (sinon l'échec de K0 pourrait être une dégradation générale, non structurelle).
Un type est **informatif par l'écart au budget B** si V1 ∧ V2 ∧ V4 ; **informatif par le coût** si V1 ∧ V3 ∧ V4.
**L'instrument est valide** si au moins 2 types sont informatifs (écart à au moins un budget, ou coût). Sinon : CONS-UNIT2 v2 **non informatif**, aucune variante supplémentaire.
K1 est rapporté comme diagnostic (absorption par l'opérateur) et n'entre pas dans le critère.
Mesures 200 flux par type (événement unique injecté, K = 2–4), graines d'évaluation identiques entre conditions et budgets.
