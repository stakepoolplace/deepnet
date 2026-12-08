# V20 — Diagnostic développemental (échelle R0–R5, curriculum J0/J1/J2) : critères fixés avant évaluation

Statut : DIAGNOSTIC (pas confirmatoire). Rédigé après le lancement de la graine 1 mais avant lecture de tout résultat final (seuls des points de contrôle à 10 % de CMP/BASE pouvaient exister ; un essai de fumée à 2 % d'échelle, J2, était au hasard). Les seuils ci-dessous ne seront pas modifiés après observation.

## Instruments
`fr.rcrn.icl.RelLadder` (tâches R0–R4 ; R5 = leurres et valeurs inédites en évaluation finale). Quotas par tâche (séquences) : R0 10 000, R1 50 000, R2 50 000, R3 60 000, R4 100 000 (échelle 1,0). Régimes : J0 (séquentiel strict), J1 (cumulatif : 70 % du quota d'une tâche dans son étage, 30 % répartis sur les étages suivants), J2 (mélange) — **même contenu, même nombre d'exemples par tâche, seul l'ordre diffère**. Régimes de contenu : CMP (R0+R1), BASE (R0+R1+R2), INT (R3+R4), J2 (tout). Mêmes hyperparamètres (d=64, 3 couches, 4 têtes, lr 2e-3 cosinus, lot 8). R3/R4 : objectif de politique M0 + perte auxiliaire perceptive, sans leurre, sans valeur inédite à l'entraînement. Information privilégiée : R2 fournit P (instrument diagnostique, absent des évaluations autonomes R3/R4/R5).
Évaluation : instance 777, n = 300 (R0/R1/R2 paires), n = 60 (décisions R2/R3/R4, final), n = 40 (points de contrôle).

## Critères de maîtrise (niveau « maîtrisé »)
- R0 : exactitude sur objets inédits (combinaisons non vues) ≥ 0,95.
- R1 : exactitude std ≥ 0,90 **et** combo (paires de valeurs jamais vues ensemble) ≥ 0,90 ; newv (valeurs 10–14 jamais entraînées), far (5 objets intercalés), neg (inégalité) et multi (≥ 2 propriétés) rapportés séparément avec le même seuil 0,90.
- R2 : décision (15 paires, P fourni) ≥ 0,80 ; exactitude de paire ≥ 0,90.
- R3 (S, sans leurre) : décision ≥ 0,60 (plancher structurel 1/3).
- R4 (D, N, M) : décision ≥ 0,60 chacune ; porte de marge d'ICL-01a″ inchangée (borne basse > 0,40 en D std, N ≥ 40 par modèle dans le confirmatoire).
- Premier niveau bloquant = plus bas niveau non maîtrisé dans le régime le plus favorable (J1/J2).

## Effets comparés (diagnostic ; un effet n'est retenu que si de même signe sur toutes les graines disponibles)
- Curriculum : J1 − J2 et J1 − J0 sur la moyenne des décisions R3/R4 ; seuil d'intérêt ±0,10 ; aucun effet déclaré avec une seule graine.
- Remontant (bas → haut) : INT contre J2 sur R3/R4 (seuil +0,10).
- Descendant (haut → bas) : J2 − BASE sur R1 combo, R1 newv, R2 dec (seuil +0,05) ; BASE − CMP sur R1 (rôle de R2).
- Utilisation du contexte (mêmes poids) : D_std − D_MASK ≥ 0,10 et D_std − D_PERM ≥ 0,10 ; paires contrefactuelles jointes ≥ 0,25 (plancher structurel 0,11).
- Un résultat avec une seule initialisation n'est jamais présenté comme réfutation ou démonstration générale.

## Autres règles
- Le décompte des correspondances (référence 1,00 sur D/N/M) reste le plafond de référence ; une réussite neuronale démontrerait une intégration d'évidences, pas une abstraction générale.
- Valeurs inédites : les embeddings de 10–14 ne sont jamais mis à jour à l'entraînement (aucun gradient) ; un échec newv ne démontre pas l'incapacité de comparer (voir audit des embeddings).
- Pas de passage à ICL-01a″ confirmatoire sans présentation du protocole actualisé.
