# ACTION-GRAMMAR HNA · Validation technique du prédicteur

N3 reçoit la scène, l'état constitué de facteurs observables, une action fournie et des positions de lecture. Les sorties renseignent la faisabilité et les facteurs dynamiques. Chaque facteur reprend son plongement d'entrée, selon sa distribution prédite, en mode SOFT_FACTORS. LATENT transmet les positions de lecture brutes. L'oracle d'argument passe par l'adaptateur d'évaluation `HnaActionRollout`. L'apprentissage reçoit seulement les conséquences et la faisabilité comme cibles.

Ce gel technique vérifie causalité d'un pas, compatibilité du premier pas dans la même observation et rétropropagation finie sur deux actions. Il ne prescrit ni ne lance un entraînement de comparaison.
