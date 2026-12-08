# REPORT V21 — GW-02, étape 0 (fonctions élémentaires) — 2026-12-06

Protocole : `PREREGISTRATION_V21_GW02.md` (gel `freeze-gw02.txt`). **L'étape 1 n'est PAS lancée** (instruction explicite) ; ce rapport présente les résultats par architecture avant toute décision. Régime FINAL, lr 1e-3, graine 1, 20 000 exemples, 1 exécution par cellule (6 exécutions). Critère de lecture : TRAIN ≥ 0,97 = « apprend ». Mesures d'entraînement seulement ; aucune généralisation évaluée à cette étape.

| Tâche | G0 (Transformer plat, 416 458 p.) | G3 (espace de travail global, 442 058 p.) |
|---|---|---|
| E1a LOOKF (consulter f[s]) | 1,000 | 1,000 |
| E1b LOOKG (consulter g[s]) | 1,000 | **0,883** (gradient B dominant, ≈ 1,5 ; en baisse lente : 0,66 → 0,85 → 0,89) |
| E1c COMBINE (tables fournies, (s,op) → réponse) | 1,000 | 1,000 |

Lecture (descriptive, une graine) :
- Les trois fonctions élémentaires sont apprises par G0. La combinaison de (s, op) à partir de tables fournies est apprise par G0 et G3 : la combinaison et le transport ne sont pas le verrou.
- G3 apprend E1a et E1c, mais E1b n'atteint pas 0,97 à 20 000 exemples (0,883, courbe encore croissante, pas un plateau établi) : « non apprise à ce budget », pas « impossible ». Cause non identifiée (une seule graine ; G3 plus lente sur E1a aussi : 0,75 à 12 000 exemples). Aucune conclusion sur G3 vs G0 : G0 converge plus vite par exemple (TRAIN = 1,0 dès 12 000) mais coûte ≈ 2× plus de secondes par exemple.
- Le déficit de GW-01 n'est donc pas dû à une impossibilité des fonctions élémentaires pour G0 ; l'écart vient de l'enchaînement/attribution du crédit à travers plusieurs consultations (non testé ici ; c'est l'objet de l'étape 1).
- Colonne COMP : `NaN` = non mesurée (pas de partition de généralisation à l'étape 0).
Décision requise avant l'étape 1 (14 exécutions préparées dans `jobs_gw02_S1.txt`, non lancées) : à prendre par l'utilisateur après lecture de ce tableau. Éléments à peser : G3/E1b incomplète (peut justifier une réplication à 40 000 exemples avant d'interpréter une différence d'architecture).
