# Préenregistrement V21 — MLC-S1 GEN : objectifs intermédiaires génériques et réplication du plateau budgétaire (pilote borné)
Rédigé avant exécution (essais techniques de 20 mises à jour, graine 99, hors analyse ; contrôles `mlcs/gen/selftest-mlcs1gen.txt`, 9/9).
Antécédents :
- `REPORT_V21_MLCS1REP.md` : M3 maîtrise S1 avec deux décalages choisis par le concepteur.
- `REPORT_V21_MLCS1_DIAG.md`, addendum TF6k : transition vers 3 000–4 500 mises à jour, une graine.

## Question
Les étapes intermédiaires utiles peuvent-elles être apprises sans que le concepteur choisisse leurs positions ?

## Plan
**Partie 1 — réplication du plateau budgétaire.** `MlcS1Diag train <graine> 6000`, TF identique au diagnostic, graines 2 et 3. La graine 1 existe déjà.

**Partie 2 — bras** (`MlcS1Gen`, classes `/tmp/icl-rel43` ; instrument et modèle de `MlcS1Rep` inchangés). 6 000 mises à jour, lot 32, graines d'initialisation 1–3. Le flux d'épisodes est tiré de la graine : MLC-S1 n'a pas de « monde » distinct, les mots sont des symboles arbitraires tirés par épisode. 12 exécutions.

| Bras | Objectif auxiliaire | Choix du concepteur |
|---|---|---|
| G0 | aucun (référence à budget suffisant) | — |
| G1 | M3 de MlcS1Rep : à chaque couleur, jeton −2 ; à ANS, jeton −1 | positions et décalages |
| G2 | à chaque position i, tous les jetons passés i−k, k = 1…23 ; une tête par décalage | aucun (décalages bornés par la longueur maximale d'entraînement) |
| G3 | 2 décalages tirés uniformément dans 1…23 **à chaque mise à jour**, toutes positions | aucun |

- Contribution auxiliaire totale normalisée à 0,5 : moyenne des décalages actifs, chacun étant la moyenne sur ses positions admissibles. La perte d'observation est commune à tous les bras (0,5).
- Cibles causalement accessibles. La réponse n'est jamais dans la séquence. Pas d'information privilégiée.
- Contrôlés et rapportés : mises à jour, jetons, nombre de cibles auxiliaires, paramètres (têtes : G2/G3 250 300 contre 208 440), temps.

## Mesures
- Toutes les 250 mises à jour : exactitude à np 3, 4, 5 (200 épisodes chacun).
  - **première maîtrise** : np 3–5 ≥ 0,95 ;
  - **maîtrise stable** : deux évaluations consécutives.
- En fin d'entraînement :
  - np 1–7 (300 épisodes ; np 6–7 hors distribution) ;
  - interventions : clé, liaison interrogée, autre liaison, permutation ;
  - échange d'activations ;
  - sondes linéaires ridge à ANS, par couche : identification de la clé (10 classes) et récupération de la valeur (6 classes). Le niveau de la sonde « valeur » à l'initialisation (≈ 0,44 après 20 mises à jour) est la référence.

## Critères
- **R (réplication du plateau budgétaire)** : TF diagnostic graines 2 et 3, plus G0 graines 1–3. Rapport du nombre d'exécutions qui atteignent la maîtrise avant 6 000 et de la position de la transition. **Descriptif.**
- **Contrastes principaux** (mises à jour jusqu'à la maîtrise stable, censurées à 6 000) :
  - **C1 : G2 vs G0** ;
  - **C2 : G3 vs G0**.

  Un objectif générique « suffit » si le bras atteint la maîtrise stable dans **3/3** graines avec un nombre de mises à jour ≤ **0,5 ×** celui de G0 dans **chaque** graine appariée.
- **Circuit** (bras qui maîtrisent) : mêmes seuils que `PREREGISTRATION_V21_MLCS1REP.md` (0,90 / 0,90 / 0,95 / 0,95).
- **Séparé** : np 6–7 hors distribution. Une accélération n'est pas une preuve de généralisation hors distribution.

## Arrêt et suites
- **G4 (pondération apprise)** n'est lancé que si G2 ou G3 échoue partiellement : maîtrise dans 1–2/3 graines, ou accélération inférieure au seuil. Nouveau préenregistrement requis.
- S2–S5 restent fermés.
