# PRÉENREGISTREMENT V21 — CONS-UNIT2 v2 : réorganisation vs adaptation sous changements structurels (pilote borné) — gelé le 2026-12-07
Directive « V21 — Première validation expérimentale de HCMT… », §12. Instrument `fr.rcrn.icl.Seg10` (monde W″), contrôles 16/16 × 3 lexiques.
Gelé **après** le contrôle de validité (lexiques 31, 37, 41 ; satisfait, `consunit2/v2/validite_v2.txt`) et **avant** toute exécution de K2/K3 au-delà des contrôles techniques (30 maj.). Empreintes : `consunit2/v2/freeze-consunit2v2.txt`. **Pilote NON lancé.**

Nomenclature : K0–K4 (≠ partitions réservées C1–C4, non utilisées).

## Conditions (même construction partagée, même budget d'adaptation, mêmes graines d'évaluation)
| Condition | Structure | Plasticité |
|---|---|---|
| K0 adaptation complète | ancienne bibliothèque | unités + opérateur |
| K1 opérateur figé (diagnostic) | ancienne bibliothèque | unités seules |
| K2 réorganisation structurelle | détection sans oracle + révision à chaque ronde | unités signalées/créées seules ; opérateur figé |
| K3 adaptation + réorganisation | détection sans oracle + révision à chaque ronde | unités + opérateur |
| K4 oracle de réorganisation | bibliothèque de W″ | unités + opérateur (référence de K0/K3) |
| K4f oracle, plasticité de K2 | bibliothèque de W″ | unités nouvelles seules ; opérateur figé (référence de K2) |

## Plan
- Lexiques **43, 47, 53** (jamais utilisés, ni en validité ni en contrôles) × initialisations **1, 2** = 6 exécutions par condition et budget.
- Construction : STAT_reorg (`Seg08.build`), 3 000 maj., N = 60. Budgets totaux B ∈ {300, 900, 2 700}, 3 rondes de B/3.
- K0, K1, K4, K4f (sans révision) : une exécution à 2 700 maj., lue aux points 300/900/2 700 (équivalent strict, lr constant). K2, K3 : une exécution par budget.
- Évaluation : 200 flux par type (événement unique injecté, K = 2–4) ; courbes tous les min(150, B/3) maj.
- Coût estimé : ≈ 1,5–3 h murales avec 2 processus locaux.

## Critères principaux (sur les types valides de la validité : a, b, c, d)
- **P1 adaptation + réorganisation (K3 vs K0)** : pour un type t et un budget B, K3(t,B) − K0(t,B) ≥ +0,05 dans ≥ 5/6 exécutions, avec conservation des unités non affectées ≥ 0,90 et exactitude « aucun » ≥ 0,95 dans ces exécutions. Rapporté par type × budget ; P1 est satisfait pour t s'il l'est à au moins un budget B ∈ {900, 2 700} (B = 300 rapporté, non décisif : « aucun » de K0 < 0,90 dans la validité).
- **P2 coût de récupération (K3 vs K0)** : maj. pour atteindre 0,90 sur t (courbe de l'exécution à 2 700) : K3 ≤ ½ K0 dans ≥ 4/6 exécutions (K0 sans atteinte = > 2 700). La réorganisation peut être utile même si K0 finit par résoudre la tâche.
- **P3 réorganisation pure (K2 vs K1)** : K2(t,B) − K1(t,B) ≥ +0,05 dans ≥ 5/6 ; écart à K4f rapporté (K4f n'atteint pas 0,95 sur tous les types : voir validité, limite de la plasticité figée).
- **P4 réparation structurelle** : opération attendue (a : N1 et N2 actifs et cA abandonné ; b : B1 et B2 ; c : au moins un idiome F ; d : paires de contexte ou domaine révisé) présente dans ≥ 4/6 exécutions K3 (et K2), par type, au budget 2 700.
- **P5 détection** : rappel ≥ 0,70 et précision ≥ 0,50 (cibles : unités fausses au moment de la détection), K2 et K3.
- **Coûts rapportés simultanément** (descriptifs) : unités actives et dérive des vecteurs non affectés (représentation), applications de l'opérateur par flux (composition), dérive de l'opérateur, opérations et requêtes de détection/expériences (réorganisation), maj. jusqu'à 0,90 (récupération). Le bilan coût de K3 (requêtes) vs gain de maj. est rapporté, sans conversion arbitraire.
- **Non informatif** : si, pour tous les types et budgets, |K3 − K0| < 0,05 et |K2 − K1| < 0,05 et P2 non satisfait, le pilote est déclaré non informatif sur l'utilité de la réorganisation ; aucune variante supplémentaire.

## Limites déclarées
- Opérations de révision symboliques (copie de Seg09/Seg06), décision par utilité et cohérence ; la détection est sans oracle mais conçue.
- K4f (oracle + opérateur figé) n'atteint pas toujours la résolubilité (validité : lex 37 b 0,36, d 0,45 ; lex 41 c 0,47, d 0,62) : avec un opérateur figé, certaines unités nouvelles ne s'apprennent pas en 2 700 maj. Les conclusions sur K2 sont donc limitées par la plasticité figée.
- Un seul générateur (SEG-05) ; 3 lexiques × 2 initialisations.
