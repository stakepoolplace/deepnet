# REPORT V21 — MLC-S1 : répétition, variation et objectifs intermédiaires (pilote M0–M5) — 2026-12-06
Protocole figé : `PREREGISTRATION_V21_MLCS1REP.md` (`freeze-mlcs1rep.txt`). 21 exécutions = 7 bras × 3 graines, 2 000 mises à jour, lot 32, PC distant.
- Journaux `mlcs/rep/` ; synthèse `mlcs/rep/summary.txt`.
- Évaluation au format S1 de MLC-S, présentation unique, 300 épisodes par np.
- np6 est hors de la distribution d'entraînement (np 2–5).

## Résultats
| bras | moy. np3–5 par graine | np6 par graine | maîtrise (≥0,95 np3–5) | 1re maîtrise (maj.) | clé suit | liaison suit | autre inchangé | permutation inchangé |
|---|---|---|---|---|---|---|---|---|
| M0 | 0.426 / 0.405 / 0.448 | 0.35 / 0.30 / 0.30 | 0/3 | — / — / — | 0.26–0.32 | 0.39–0.42 | 0.47–0.53 | 0.78–0.87 |
| M0L | 0.409 / 0.389 / 0.428 | 0.34 / 0.29 / 0.28 | 0/3 | — / — / — | 0.28–0.35 | 0.33–0.42 | 0.52–0.58 | 0.67–0.78 |
| M1 | 0.417 / 0.424 / 0.427 | 0.33 / 0.35 / 0.30 | 0/3 | — / — / — | 0.30–0.34 | 0.40–0.44 | 0.47–0.58 | 0.62–0.76 |
| M2 | 0.402 / 0.396 / 0.418 | 0.32 / 0.31 / 0.30 | 0/3 | — / — / — | 0.26–0.35 | 0.41–0.42 | 0.49–0.55 | 0.74–0.91 |
| M3 | 1.000 / 1.000 / 1.000 | 0.32 / 0.58 / 0.37 | 3/3 | 500 / 500 / 500 | 1.00–1.00 | 1.00–1.00 | 1.00–1.00 | 1.00–1.00 |
| M4 | 1.000 / 1.000 / 0.999 | 0.28 / 0.77 / 0.34 | 3/3 | 1000 / 1000 / 1000 | 1.00–1.00 | 1.00–1.00 | 1.00–1.00 | 0.99–1.00 |
| M5 | 1.000 / 1.000 / 1.000 | 0.84 / 0.76 / 0.83 | 3/3 | 1500 / 1500 / 1500 | 1.00–1.00 | 1.00–1.00 | 1.00–1.00 | 1.00–1.00 |

M2 vs M0 : Δ=-0.021, séparation=False

M3 vs M0 : Δ=+0.574, séparation=True

M1 vs M2 : Δ=+0.017, séparation=False

M0L vs M0 : Δ=-0.017, séparation=False

Coûts :
- M0, M3, M4, M5 : 64 000 épisodes uniques, ≈ 1,15 M jetons ;
- M0L, M1, M2 : 64 000 épisodes, ≈ 2,05 M jetons ;
- chaque paire est présentée une fois (deux fois pour M1/M2), distractrices comprises.

## Verdicts (critères figés)
- **Maîtrise de S1** :
  - **M3 3/3** (dès 500 mises à jour dans les 3 graines) ;
  - oracles M4 3/3 et M5 3/3 ;
  - M0, M0L, M1, M2 : 0/3, sur le plateau (0,39–0,45 ; référence « couleur présente au hasard » ≈ 0,38–0,43).
- **C1, répétition dans des contextes variés (M2 vs M0)** : Δ = −0,021. **Non satisfait.** La répétition identique (M1) et la longueur (M0L) sont également sans effet.
- **C2, objectifs intermédiaires construits depuis les observations (M3 vs M0)** : Δ = +0,574, séparation complète. **Satisfait.**
- **Circuit** (bras qui maîtrisent : M3, M4, M5) : toutes les interventions sont ≥ 0,99.
  - clé changée → la réponse suit ;
  - liaison interrogée changée → la réponse suit ;
  - autre liaison changée → réponse inchangée ;
  - permutation des paires → réponse inchangée.
  **Satisfait.**
- **Échange d'activations** (descriptif) : chez M3, l'information décisive se trouve à la position de la clé à l'entrée de la couche 0, puis à la position ANS dès l'entrée de la couche 1 (graines 1 et 3) ou 2 (graine 2). C'est un transfert localisé en une couche, compatible avec un circuit d'induction : la clé est recopiée à ANS, puis la couleur est récupérée. M4 transfère plus tard (couche 2–3).

## Interprétation et limites
- **Ce que montre C2.** Le blocage (plateau à 2 000 mises à jour ; transition vers 3 000–4 500 pour TF, une graine, `REPORT_V21_MLCS1_DIAG.md`) est levé par des objectifs qui rendent **chaque étape** du circuit utile avant que le circuit complet existe. Aucune information privilégiée n'est fournie : les cibles sont des jetons de l'entrée.
- **Ce que C2 ne montre pas.** Les deux décalages (« deux positions avant » à chaque couleur, « jeton précédent » à ANS) ont été **choisis par le concepteur** en connaissant la structure du format. Ils désignent exactement les deux étapes identifiées par le diagnostic. Il s'agit d'un **prior structurel**, pas d'une découverte autonome des étapes. M3 maîtrise d'ailleurs plus vite que les oracles M4/M5 (500 contre 1 000–1 500), ce qui confirme qu'il reçoit les deux étapes et non une seule.
- **La répétition et la variation des expériences n'aident pas** à ce budget. Dans ce format, la répétition d'une paire ne rend pas sa couleur prédictible avant la requête, puisque la perte d'observation porte sur les couleurs à « = ». L'hypothèse « répétition de paires → induction auto-supervisée » (suite proposée du diagnostic) est **réfutée dans cette forme**.
- **np6 (longueur hors distribution)** n'est généralisé que par M5, la clé fournie (0,76–0,84). M3 donne 0,32–0,58. Le circuit appris par M3 ne s'étend pas à une paire de plus.
- **S2–S5 restent fermés** : la maîtrise de S1 n'est obtenue qu'avec un prior structurel du concepteur.
- **Suite possible, non lancée et à préenregistrer** : un objectif auxiliaire **générique**, sans décalage choisi (prédire les jetons à tous les décalages 1…k, ou un objectif de reconstruction du contexte), pour savoir si le système peut lui-même trouver les étapes utiles.
