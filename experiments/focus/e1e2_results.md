# E1/E2 — navigation hiérarchique et qualité d'attention (domaines de TEST, plus profonds et plus ramifiés que ceux d'entraînement)

3 graines ; 100 épisodes par commande et par graine ; cellule : moyenne (min–max).

## E1 — masse de la proximité ρ sur l'ensemble cible (hors focale), politique de zoom apprise

| modèle | IN | OUT | OUT2 | SIB | REL | moyenne |
|---|---|---|---|---|---|---|
| zoom (ρ) | 0.99 (0.99–0.99) | 0.99 (0.98–0.99) | 0.98 (0.98–0.98) | 0.98 (0.98–0.98) | 0.99 (0.99–0.99) | 0.99 |
| hasard (|cible|/(n−1)) | 0.18 (0.15–0.20) | 0.09 (0.09–0.10) | 0.09 (0.09–0.10) | 0.12 (0.11–0.14) | 0.10 (0.09–0.11) | 0.12 |

## E2 — précision top-1 (argmax dans l'ensemble cible)

| modèle | IN | OUT | OUT2 | SIB | REL | moyenne |
|---|---|---|---|---|---|---|
| M0 attention sans focale (uniforme, exact) | 0.18 (0.15–0.20) | 0.09 (0.09–0.10) | 0.09 (0.09–0.10) | 0.12 (0.11–0.14) | 0.10 (0.09–0.11) | 0.12 |
| M1 ancien moteur : relations 1 saut | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 0.26 (0.26–0.27) | 0.14 (0.14–0.14) | 1.00 (1.00–1.00) | 0.68 |
| M1+ ancien moteur + traits 2 sauts fournis | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 |
| M2 zoom | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 |

Paramètres : M1 259, M1+ 325, M2 4991. Mêmes épisodes, même budget (20 epochs, lot 16, Adam 3e-3).
