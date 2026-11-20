# E1/E2 — navigation hiérarchique et qualité d'attention (domaines de TEST, plus profonds et plus ramifiés que ceux d'entraînement)

3 graines ; 100 épisodes par commande et par graine ; cellule : moyenne (min–max).

## E1 — masse de la proximité ρ sur l'ensemble cible (hors focale), politique de zoom apprise

| modèle | IN | OUT | OUT2 | SIB | REL | moyenne |
|---|---|---|---|---|---|---|
| zoom (ρ) | 0.95 (0.95–0.95) | 0.91 (0.91–0.92) | 0.36 (0.35–0.36) | 0.12 (0.02–0.18) | 0.98 (0.98–0.99) | 0.66 |
| hasard (|cible|/(n−1)) | 0.16 (0.15–0.18) | 0.10 (0.10–0.11) | 0.10 (0.10–0.11) | 0.14 (0.13–0.15) | 0.10 (0.10–0.11) | 0.12 |

## E2 — précision top-1 (argmax dans l'ensemble cible)

| modèle | IN | OUT | OUT2 | SIB | REL | moyenne |
|---|---|---|---|---|---|---|
| M0 attention sans focale (uniforme, exact) | 0.16 (0.15–0.18) | 0.10 (0.10–0.11) | 0.10 (0.10–0.11) | 0.14 (0.13–0.15) | 0.10 (0.10–0.11) | 0.12 |
| M1 ancien moteur : relations 1 saut | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 0.32 (0.27–0.37) | 0.08 (0.05–0.09) | 1.00 (1.00–1.00) | 0.68 |
| M1+ ancien moteur + traits 2 sauts fournis | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 |
| M2 zoom | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 0.06 (0.05–0.07) | 0.01 (0.00–0.02) | 1.00 (1.00–1.00) | 0.61 |

Paramètres : M1 259, M1+ 325, M2 4463. Mêmes épisodes, même budget (20 epochs, lot 16, Adam 3e-3).
