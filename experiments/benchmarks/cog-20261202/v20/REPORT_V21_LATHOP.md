# REPORT V21 LAT-HOP — pilote du raisonnement continu (18 exécutions, 6 conditions × 3 graines, 120k exemples, n=2)

Statut : exploratoire préenregistré (`PREREGISTRATION_V21_LATHOP.md`, `freeze-lathop.txt`). Instrument HOP : permutation de 6 symboles en contexte, réponse π³(s) ; raccourci sans contexte 0,329. Modèle `LatTransformer` (d=64, 79 557 paramètres). Erratum : `lathop/ERRATUM_CUR.txt` (évaluation CUR à 99 étapes → crash ; CUR_s1 relancée après correctif, ancien journal conservé `CUR_n2_s1.crash_avant_correctif.log`).

| condition | s1 | s2 | s3 | lecture |
|---|---|---|---|---|
| T0 (direct, 0 étape) | 0,353 | 0,371 | 0,347 | raccourci |
| DISC (étapes discrètes intermédiaires) | 1,000 | 1,000 | 1,000 | résolu ; Soft Thinking à l'inférence : 1,000 |
| PAUSE (calcul supplémentaire sans réinjection, n=2) | 0,386 | 0,340 | 0,347 | raccourci |
| SOFT (Soft Thinking entraîné, n=2) | 0,346 | 0,347 | 0,347 | raccourci |
| COCO (COCONUT sans curriculum, n=2) | 0,347 | 0,345 | 0,348 | raccourci |
| CUR (COCONUT avec curriculum, n=2) | 0,315 | **1,000** | **1,000** | 2/3 |

## Lecture
- **Fonctionnement technique** : les quatre mécanismes s'exécutent, sont différentiables et désactivables (n=0 ≡ direct). Les étapes discrètes (DISC) résolvent la tâche ; l'inférence Soft Thinking sur ce modèle DISC donne le même 1,000 (pas de dégradation).
- **Curriculum** : seul CUR apprend avec étapes latentes, comme dans la littérature COCONUT (sans curriculum ≈ sans chaîne). Sur CUR_s2 et s3, remplacer les états latents par ceux d'un autre exemple fait tomber l'exactitude à 0,16 : les états latents sont **utilisés causalement**. CUR_s1 avait atteint 1,000 à 72k puis a effondré (0,27 à 96k, 0,315 final) à la transition vers l'étape toute-latente : instabilité de curriculum, non récupérée (une graine sur trois, conservée).
- **Contrôle équivalent en calcul** : PAUSE (même nombre d'étapes sans réinjection) reste au raccourci : ce n'est pas le calcul supplémentaire seul, mais la réinjection soutenue par le curriculum.
- Soft Thinking *entraîné* et COCONUT sans curriculum : résultats négatifs, conservés ; ce n'est pas une réfutation générale (un instrument, 120k, une profondeur, hyperparamètres non balayés).
- Sécurité de lecture : réussite technique ≠ intérêt scientifique. HOP admet une solution discrète triviale (DISC) ; le latent n'est pas supérieur au discret ici.

## Limites
n=2 seulement (profondeurs 1, 4 non lancées), 3 graines, un instrument, coût d'inférence 2–3 ms/ex. Aucun seuil modifié après observation.
