# Note de pilotage C5 (diagnostique, NON préenregistré, graines de pilotage 1–4 et 101–102 déjà consommées)

Statut : infrastructure construite et vérifiée mécaniquement ; **aucun préenregistrement gelé, aucune expérience principale lancée** (demande : « ne lance pas immédiatement une expérimentation massive »).

## Infrastructure
`world5.py` (monde à propriétés corrélées + chimères, instrument `dissoc` jamais fourni à l'agent), `hyp5.py` (R0 = une hypothèse par extension, tirage aléatoire à égalité ; R1 = classes d'extension × modèles de signature distincte sur sondes ; mêmes parcours/pool « composition » C4/agrégation), `c5lib.py` (politiques RAND, FRONT, NOVEL, SURP, DISC1 [incertitude de R0 = C01], DISC2 [R1 = C11], DISC2E [entropie pseudo-pondérée, exploratoire], PRIV [contrôle positif privilégié] ; rejeu sur V17/R0/R1/B3), `c5_run.py`, `exp_bench.py` (EXP-01/02/03/04/09/10/11).

## Constats de pilotage
1. **Étiquette** : avec acteur consommé, l'étiquette poolée (ramassage, bascule) noie la règle d'ouverture (règles parasites, Q = 0,5). Corrigé dans l'instrument (acteur persistant, réponse locale = ouverture seulement) — le défaut reste celui de C3/C4, non traité ici.
2. **Incertitude exploitable** : DISC1/DISC2 retombent sur l'aléatoire dans 70–100 % des décisions (désaccord nul dans l'état courant). La manipulation « C01/C11 active » n'est donc **pas démontrée** avec ce protocole ; elle ne l'est que dans des états construits (exp_bench).
3. **Nécessité de la préparation** : si la main est consommée par un clic de porte, les expériences discriminantes exigent 2 actions ; si elle persiste, l'exploration aléatoire atteint déjà Q = 1,0 à 150 actions dans la plupart des graines (marge de gain faible) mais avec forte instabilité entre points de contrôle (0,5 ↔ 1,0).
4. **États construits** (exp_bench, 2 graines, 6 s chacune) : EXP-02 OK (D = 0 sur actions non informatives) ; EXP-03 : l'action de plus fort désaccord dissocie dans 3/4 états (graine 101), 0/4 (graine 102, rivales absentes de l'ensemble) ; EXP-04 : 3 expériences éliminent 3 rivales, Q = 1,0 (graine 101) ; EXP-01 : R1 conserve la vraie famille dans 1/2 graines contre 0/2 pour R0 ; EXP-11 : le drapeau d'inadéquation n'a répondu que dans 1/2 cas (la parité de la somme des couleurs est approchée à 0,97 par des constantes) → **ce détecteur n'est pas fiable**.
5. Instabilité d'induction : Q oscille entre points de contrôle même sans nouvelle dissociation.

## Conséquence
Le protocole factoriel 2×2 tel que demandé n'est pas encore évaluable : pas d'incertitude exploitable en C01/C11 hors états construits, marge faible en main persistante, expériences à préparation en main consommée. Redéfinition proposée (à valider avant préenregistrement) dans le message de clôture.
