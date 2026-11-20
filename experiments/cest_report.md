# Benchmark CEST (régime principal)

Graines : 5 · epochs : 24 · épisodes d'entraînement : base n=500 par famille · moyenne ± IC95 (Student) sur les graines · jeux de test à graines fixes, exclus de l'entraînement par construction.

Variantes : **A** RCRN initial (contexte = domaine + objectif) · **B** routeur à 4 contextes PRÉDÉFINIS · **C** contextes émergents · **D** C + mémoire de contextes.

## Résultats

| Métrique | A_INITIAL | B_PREDEFINED_ROUTER | C_EMERGENT | D_EMERGENT_MEMORY |
|---|---|---|---|---|
| end_to_end_reasoning_accuracy (IID, %) | 99.8 ± 0.7 | 99.8 ± 0.6 | 98.0 ± 5.7 | 99.8 ± 0.4 |
| skill_activation_accuracy (IID, %) | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| operation_selection_accuracy (IID, %) | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| operand_selection_accuracy (IID, %) | 99.9 ± 0.3 | 99.9 ± 0.2 | 99.1 ± 2.6 | 99.9 ± 0.2 |
| contextual_attention_relevance (masse sur les opérandes de référence, %) | 98.6 ± 1.0 | 99.2 ± 1.6 | 98.2 ± 1.2 | 98.1 ± 1.5 |
|   … même modèle, contexte supprimé de l'attention (%) | 95.9 ± 1.9 | 97.7 ± 4.0 | 97.3 ± 1.9 | 97.8 ± 1.4 |
| context_emergence_accuracy (IID, %) | 0.0 ± 0.0 | 0.0 ± 0.0 | 81.0 ± 11.1 | 83.6 ± 7.1 |
| context_composition_accuracy (COMPOSITIONAL, %) | 0.0 ± 0.0 | 0.0 ± 0.0 | 22.4 ± 18.5 | 29.3 ± 15.9 |
| context_return_accuracy (épisodes imbriqués, IID, %) | 100.0 ± 0.0 | 100.0 ± 0.0 | 89.8 ± 28.5 | 100.0 ± 0.0 |
| cross_domain_transfer_accuracy (NEW_SURFACE, %) | 81.3 ± 10.7 | 78.3 ± 7.1 | 76.6 ± 6.6 | 82.6 ± 4.1 |
| compositional_generalization (COMPOSITIONAL, %) | 39.0 ± 2.2 | 39.3 ± 1.4 | 37.3 ± 1.2 | 32.6 ± 16.3 |
| context_reuse_accuracy (CONVENTION, épisodes de test, %) | 47.7 ± 6.9 | 46.8 ± 3.3 | 46.3 ± 4.0 | 94.3 ± 4.5 |
| contrôle négatif : lecture seule, mêmes faits (CONTROL_LOOKUP, %) | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| contrôle négatif : calcul, mêmes faits (CONTROL_COMPUTE, %) | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |

## Ablation de la mémoire (variante D, même modèle, mémoire active ou non au test)

| Condition | context_reuse_accuracy (%) | end_to_end sur CONVENTION (%) |
|---|---|---|
| avec mémoire | 94.3 ± 4.5 | 95.6 ± 3.6 |
| sans mémoire (ablation) | 47.0 ± 4.1 | 64.1 ± 3.1 |

## Réussite par famille (IID, %)

| Famille | A_INITIAL | B_PREDEFINED_ROUTER | C_EMERGENT | D_EMERGENT_MEMORY |
|---|---|---|---|---|
| EXPLICIT | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| IMPLICIT_PHYS | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| IMPLICIT_TEMP | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| NESTED | 100.0 ± 0.0 | 100.0 ± 0.0 | 89.8 ± 28.5 | 100.0 ± 0.0 |
| NO_COMPUTE | 98.8 ± 3.5 | 99.0 ± 2.8 | 100.0 ± 0.0 | 99.0 ± 2.0 |

## Coûts

| Variante | paramètres | entraînement (s) | mémoire allouée par l'entraînement (Mo, ≠ pic) | inférence (ms/épisode) | nœuds du graphe | nœuds contextuels | pas de raisonnement | gradients finis |
|---|---|---|---|---|---|---|---|---|
| A_INITIAL | 129785 | 438.83 ± 114.62 | 46297.57 ± 142.55 | 2.44 ± 0.92 | 7.93 ± 0.00 | 0.00 ± 0.00 | 2.30 ± 0.00 | oui |
| B_PREDEFINED_ROUTER | 136381 | 451.56 ± 125.41 | 47322.64 ± 152.74 | 2.60 ± 1.12 | 7.93 ± 0.00 | 0.00 ± 0.00 | 2.30 ± 0.00 | oui |
| C_EMERGENT | 152682 | 510.34 ± 173.79 | 57131.93 ± 284.94 | 2.95 ± 1.05 | 9.86 ± 0.30 | 1.90 ± 0.25 | 2.33 ± 0.08 | oui |
| D_EMERGENT_MEMORY | 163018 | 513.80 ± 178.84 | 57540.06 ± 360.50 | 3.00 ± 1.56 | 9.88 ± 0.20 | 1.95 ± 0.20 | 2.30 ± 0.00 | oui |

## Comparaisons appariées (épisode par épisode, graines cumulées ; test des signes, indicatif)

| Comparaison | jeu | 1er meilleur | 1er pire | p |
|---|---|---|---|---|
| D_EMERGENT_MEMORY contre C_EMERGENT | CONVENTION | 607 | 30 | <1e-4 |
| D_EMERGENT_MEMORY contre A_INITIAL | CONVENTION | 584 | 29 | <1e-4 |
| C_EMERGENT contre A_INITIAL | IID | 5 | 41 | <1e-4 |
| C_EMERGENT contre B_PREDEFINED_ROUTER | IID | 4 | 41 | <1e-4 |
| C_EMERGENT contre B_PREDEFINED_ROUTER | COMPOSITIONAL | 19 | 35 | 0.0402 |
| C_EMERGENT contre A_INITIAL | COMPOSITIONAL | 14 | 28 | 0.0436 |
| C_EMERGENT contre B_PREDEFINED_ROUTER | NEW_SURFACE | 168 | 191 | 0.2456 |
| C_EMERGENT contre A_INITIAL | NEW_SURFACE | 146 | 211 | 0.0007 |

_Sur CONVENTION les flags couvrent tous les épisodes (démonstration comprise) ; la démonstration est résolue par les 4 variantes, l'écart vient des épisodes de test._
