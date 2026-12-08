# REPORT V21 MEM-01 — pilote (E1, 18 exécutions : M0, M1, M2, M3, M4, M6 × 3 graines, 200k)

Statut : exploratoire préenregistré (`PREREGISTRATION_V21_MEM01.md`, gel `freeze-mem01.txt`). Tableaux complets : `mem01/ANALYSE_PILOT.md`.

## Résultats
- Évaluabilité : M0 2/3, M1 3/3, M2 3/3, M3 2/3, M6 3/3 ; **M4 0/3** (TRAIN ≈ 0,55 : l'interface imposée n'apprend pas dans le budget ; CF_IID ≈ 0 aussi, signe d'un modèle qui n'a pas appris la tâche — pas d'interprétation de la factorisation).
- COMP (moyenne, min–max) : tous les bras évaluables entre ≈ 0,55 et 0,63 ; seul M6_s2 atteint 0,795 (CF_COMP 0,898) — une graine sur trois, non répliquée. Lectures : majorité « mémorisation par cellule », quelques « intermédiaire ». Aucune lecture « composition faible » au sens préenregistré sur ≥ 2/3 graines.
- Contrastes préenregistrés (min haut − max bas ≥ 0,05 sur COMP et CF_COMP) : **aucun signal** pour M2, M3, M4, M6 (tous négatifs vs M0/M1). La séparation des paramètres (M3 vs M2), l'information privilégiée (M4 vs M3) et la modularité (M6 vs M0/M1) ne sont pas soutenues.
- Interventions (greffes) : pour M2/M3/M6 les réponses strictes (réponse = celle du donneur ≠ attendue) sont ≈ 0–0,2 avec taux de copie/inertie 0,8–1,0 : la sortie suit l'entrée réceptrice, les représentations zRel/zOp ne portent pas de manière causale la relation/l'opération transférable. Les sondes linéaires (informatives) montrent que zOp encode l'opération pour M4 (1,00, par construction) et parfois M2, sans effet causal sur COMP.
- Suffisance d'information (audit) : l'interface (1 bit R(x,y)) est insuffisante pour SWP (0,76) ; (a,b) suffit (1,00) — l'interface K=4×64 n'est donc pas limitée par capacité.

## Décisions préenregistrées
- Pas de signal pour M3 ni M4 → M5 (routage appris) **non lancé** (M4 non évaluable).
- Aucun bras signalant → E2 (réplication d'un bras signalant) **non déclenchée**. M6_s2 est isolé (1/3) : à ne pas répliquer sans préenregistrement séparé ; noter qu'une graine sur trois est compatible avec la variabilité de graine déjà observée (COMP4).
- **Verdict : hypothèse de gain de composition par factorisation associatif/procédurale non soutenue dans ce pilote ; ni réfutée de façon générale** (un instrument, une partition E1, 200k, 3 graines ; M4 non évaluable est un échec d'optimisation, pas un test de l'hypothèse).

## Limites
Une partition, une taille ; M4 non optimisé (pas de modification de seuil ni de budget après observation) ; greffes mesurées sur interfaces non factorisées dans l'ensemble ; non-évaluabilité M0_s1/M3_s3 due à TRAIN 0,963–0,967 (seuil 0,97), conservée.
