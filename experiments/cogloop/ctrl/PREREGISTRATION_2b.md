# Pré-enregistrement — MVP 2b (une itération après le résultat négatif du MVP 2) — `fr.rcrn.cogloop.ctrl`

Date : 2026-11-22. Branche `cog-ctrl` (main fusionné d'abord). Commité AVANT tout entraînement 2b. Le TEST n'a servi ni au diagnostic ni au choix des modifications. Seuils de réussite INCHANGÉS :
A1–A6, B1, C1 (et A7, B2, B3, C2, D) de `PREREGISTRATION.md` §7, tels quels. Les conditions de budget (§6) aussi. CEST-15 inchangé. Rien n'est poussé.

## 1. Diagnostic (VALIDATION seulement ; `results/diag_2_s1-3.csv`, outil `CtrlDiag`)
Modèles du MVP 2, bras FULL et NO_GATE, graines 1–3, exécution libre ; étiquettes du solveur en ligne sur les ÉTATS VISITÉS PAR LA POLITIQUE (150 premiers pas). Jeux : VAL_ID (4–7 tâches nécessaires, n=60), VAL_MID (nouveau jeu de validation, graine 5005, 8–12, n=60),
VAL_CAL (14–19, n=40). Moyennes sur 6 modèles :

| jeu | succès libre | acc. par pas (action ∈ ensemble du solveur) | bonne opération (start/abort/wait) | bon pointeur si bonne op. | démarrages prématurés (l'exécuteur rejetterait) | abandons / épisode | part d'abandons de tâches NON nécessaires | rejets / épisode |
|---|---|---|---|---|---|---|---|---|
| VAL_ID (4–7) | 0,68 | 0,84 | 0,89 | 0,94 | 0,17 | 3,0 | 0,39 | 1,8 |
| VAL_MID (8–12) | 0,49 | 0,79 | 0,86 | 0,91 | 0,23 | 5,8 | 0,40 | 6,5 |
| VAL_CAL (14–19) | 0,34 | 0,70 | 0,82 | 0,86 | 0,20 | 46,0 | 0,89 | 10,5 |

Lecture (ce que les mesures établissent, et ce qu'elles n'établissent pas) :
1. Le succès chute avec la taille (0,68 → 0,49 → 0,34) ; l'exactitude par pas chute en même temps (0,84 → 0,79 → 0,70) alors que la perte d'entraînement est faible : erreur d'imitation qui s'AGGRAVE hors de la distribution de taille et se compose sur des épisodes longs
   (à 0,70 par pas, 60 décisions sans faute sont improbables). Les tailles 8–12 sont vues à l'entraînement (EXTRA) mais ne dépassent pas 12 ; 13–19 ne sont jamais vues.
2. L'erreur de POINTEUR (choix de la tâche/du mode) croît avec la taille (0,94 → 0,86) plus que l'erreur d'opération (0,89 → 0,82) mais les deux comptent ; le pointeur est donc le premier facteur, l'opération le second.
3. Piétinement : à VAL_CAL, 46 abandons par épisode dont 89 % portent sur des tâches HORS fermeture de l'objectif : le contrôleur démarre des tâches inutiles (distracteurs) puis les abandonne ; 17–23 % des démarrages seraient rejetés (prérequis/ressources non prêts).
   Les rejets (≈ 10/épisode) viennent de ces démarrages prématurés. Ce n'est PAS un problème de but atteint tard : l'échec est un temps perdu par des actions erronées.
4. Non établi : la part due à la PROFONDEUR de propagation (K = 8 tours) contre la largeur ; le diagnostic ne sépare pas les deux (hypothèse retenue : à tester par la modification M3).

## 2. Modifications (3, toutes justifiées par le diagnostic ; aucune caractéristique « prêt/nécessaire/distance au but » n'entre dans le réseau)
- **M1 — tailles d'entraînement couvrant la gamme du test** (lecture 1) : +150 instances d'entraînement EXTRA2 de 13–20 tâches nécessaires (graine 6006, familles CHAIN_FORK/LAYERED/DIAMOND seulement, signatures disjointes de tout jeu VAL/TEST ; les familles LATTICE/SKIP et toutes les structures du TEST restent inédites ; le TEST n'est pas consulté).
  Pool d'entraînement = TRAIN 200 + EXTRA 300 + EXTRA2 150 = 650 instances. DAgger : 3 tours × 100 épisodes de politique tirés uniformément du pool, 3 époques par tour (phase 0 : 8 époques).
- **M2 — pondération contre le piétinement** (lecture 3) : terme de non-vraisemblance μ·(−moyenne log(1 − p_j)) sur les actions START/ABORT bien formées dont la cible du solveur est nulle (μ = 0,5). Entraînement seulement ; aucune entrée nouvelle.
- **M3 — calcul récurrent par décision** (lecture 2/4) : K = 12 tours de propagation (au lieu de 8), mêmes poids partagés. Le nombre de passages avant par décision reste 1 (le calcul supplémentaire est interne) ; temps CPU du réseau ≈ +50 %.
Inchangés : architecture, d=32, hidden=48, 4 emplacements, lr 2e-3 puis 1e-3, lot 4, clip 1, λ_hypo 0,3, budget d'étiquette 20 000, masque, mémoire des rejets, Blind, bras, jeux VAL/TEST.

## 3. Protocole (même budget pour les 3 bras)
- **Pilote** : FULL, graines 1–3, validation seulement (`CtrlDiag`, jeux VAL_ID/VAL_MID/VAL_CAL ; `eval` avec `-Dctrl.valonly=true`). Critère GO pré-enregistré : succès moyen VAL_CAL du pilote ≥ 0,50 (MVP 2, mêmes graines FULL : 0,35). Sinon : arrêt, rapport NÉGATIF avec ces 3 graines, causes éliminées/restantes ; pas de 10 × 3.
- **Si GO** : 3 bras × graines 1–10, entraînement identique (même `Config.v2b()`), évaluation UNE fois sur VAL_ID, VAL_CAL puis TEST (même harnais que le MVP 2), puis `analyze` (contrefactuels, rétention, CPU). Aucune sélection de graine ni d'instantané ; variance rapportée.
- Verdict : mêmes critères et mêmes règles que `PREREGISTRATION.md` §7 ; comparaison 2 contre 2b par bras et par graine. Un second échec = résultat négatif documenté (causes éliminées / restantes) ; aucune troisième itération dans ce cycle.
- Reproduction : `java -Dctrl.v=2b ... CtrlMain train|eval|analyze ALL 1 10` ; modèles `models_2b/`, résultats `results/*_2b_*`, journaux `results/train2b_*.log`.

## 4. Limites déclarées d'avance
Le diagnostic porte sur 6 modèles (FULL/NO_GATE × 3 graines) et sur les 150 premiers pas ; trois modifications simultanées : si 2b réussit, on n'isolera pas laquelle agit (ablations de 2b non prévues) ; M1 augmente le coût d'étiquetage et la part de grandes instances ; l'exactitude par pas est mesurée contre un solveur tronqué à 20 000 évaluations.
