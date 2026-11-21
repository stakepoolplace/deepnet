# Pré-enregistrement — intégration des mécanismes retenus (recettes d'entraînement + liaison rôle/entité)

Rédigé le 2026-11-21, AVANT tout entraînement de ces bras, après lecture de RELATIONAL_RELIABILITY_RESULTS.md (7 bras × 10 graines) et du rapport des rôles (experiments/roles/REPORT.md, branche roles-binding fusionnée dans main). Aucun seuil historique modifié ; mêmes critères SS2 (RELATIONAL_RELIABILITY_PREREGISTRATION.md, amendement 1) ; CEST-15 inchangé.

## Conclusions tirées (résultats observés, SS2 sur 10 graines)
| bras | taux SS2 | remarque |
|---|---|---|
| A2 (référence), B2 (attention depuis l'objectif), B2×3 (calcul ×3) | 0/10 | le calcul supplémentaire n'aide pas |
| C (cohérence d'invariance SANS étiquette) | 3/10 | p = 0,21 contre B2 : non établi |
| D (corpus à chaînes concurrentes) | 8/10 | échecs : NO_COMPUTE (graines 5, 6) ; relation et arrêt parfaits (G 1,00, H ≥ 0,98) |
| E (C + D) | 5/10 | pire que D : la cohérence sans étiquette dégrade la non-régression |
| C′ (partenaires SUPERVISÉS, sans cohérence) | 8/10 | aucune défaillance NO_COMPUTE ; échecs relationnels aux graines 5 et 8 |
1. Ce qui fiabilise l'apprentissage est la SUPERVISION de variantes structurelles (D : chaînes générées ; C′ : variantes de la même base avec étiquettes), pas la contrainte de cohérence sans étiquette (C, E). H-R5 n'est pas soutenue (C′ ≥ C).
2. D et C′ ont des échecs COMPLÉMENTAIRES : D rate la lecture par objectif (NO_COMPUTE, rôle inversé : un seul des deux objectifs de recherche) mais est parfait sur la relation ; C′ n'a aucune défaillance NO_COMPUTE mais deux graines relationnelles défaillantes.
3. La liaison rôle/entité (RB, branche roles-binding) supprime la défaillance NO_COMPUTE ciblée (H-RB1 confirmée dans ce protocole) sans régression ; ses autres gains de transfert ne sont pas établis (banc saturé).

## Hypothèses (confirmatoires)
- **H-F1** : D + augmentation supervisée (F1 : corpus de D, partenaires P1/P2/P3 étiquetés comme C′) atteint un taux SS2 ≥ 0,9 (≥ 9 graines sur 10).
- **H-F2** : D + liaison rôle/entité (F2 : corpus de D, `roleBinding = true`, valeurs par défaut du protocole des rôles) atteint un taux SS2 ≥ 0,9.
- **H-F3** (recommandation) : le bras de taux SS2 le plus élevé devient la recette d'entraînement RECOMMANDÉE (à égalité : le moins coûteux). Si aucun bras n'atteint 0,9, la recommandation reste D (taux 0,8) accompagnée de la défaillance connue.
Budget : mêmes 24 époques, 1500 sessions par époque, dernier instantané, graines 1–10, mêmes jeux G, H, validation, non-régression. Coûts attendus : F1 ≈ ×3 (partenaires), F2 ≈ D. Aucun hyperparamètre réglé.

## Intégration au modèle (sans changer aucun comportement par défaut)
`CestTraining.Recipe` {BASELINE, STRUCTURAL_CORPUS, SUPERVISED_AUGMENTATION, STRUCTURAL_AUGMENTED} + `CestTraining.trainRecipe(...)` ; les modèles et résultats historiques restent identiques (`CestTraining.train` inchangé ; tests de parité). La recette recommandée par H-F3 sera documentée comme recommandée, sans devenir un défaut silencieux.

## Limites
10 graines (on ne distingue pas 8/10 de 9/10) ; monde synthétique ; la liaison rôle/entité a été validée seulement sur un banc saturé ; les bras F1 et F2 sont les deux seules combinaisons testées.
