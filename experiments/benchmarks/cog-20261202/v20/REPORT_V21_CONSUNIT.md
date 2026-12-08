# REPORT V21 — CONS-UNIT : révision locale et conservation des unités après un changement du monde — 2026-12-06 (nuit)
Protocole figé : `PREREGISTRATION_V21_CONSUNIT.md` (`freeze-consunit.txt`).
- 36 exécutions : 6 conditions × lexiques 31, 37, 41 × initialisations 1–2.
- Journaux `consunit/P1/`, analyse `consunit/analyze.py`, synthèse `consunit/summary.txt`. Contrôles 6/6.
- Changement du monde : l'effet de 3 motifs sur 12 est modifié.
- « Touchée » : l'unité contient un motif changé (vérité du générateur). Cette information n'est fournie qu'à l'oracle CO.

## Résultats
| cond | correction touchées | abandon touchées | touchées actives fausses | regroupements touchés corrigés | conservation non touchées | non touchées abandonnées | détection rappel | détection précision | K3 après | K3 avec motif changé | K3 sans motif changé | T3b | vrais mots | req. détection | req. rejeu | req. réorg. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C0 (n=6) | 0.31–0.67 (moy 0.48) | 0.33–0.69 (moy 0.52) | 0.00–0.00 (moy 0.00) | 0.00–0.33 (moy 0.16) | 0.57–0.91 (moy 0.71) | 0.09–0.43 (moy 0.29) | 0.00–0.00 (moy 0.00) | 0.00–0.00 (moy 0.00) | 0.94–0.98 (moy 0.96) | 0.92–0.99 (moy 0.95) | 0.92–1.00 (moy 0.96) | 0.94–0.98 (moy 0.97) | 14.00–15.00 (moy 14.83) | 0.00–0.00 (moy 0.00) | 0.00–0.00 (moy 0.00) | 8184.00–8930.00 (moy 8728.67) |
| C1 (n=6) | 0.14–0.50 (moy 0.37) | 0.50–0.86 (moy 0.60) | 0.00–0.12 (moy 0.03) | 0.25–1.00 (moy 0.59) | 1.00–1.00 (moy 1.00) | 0.00–0.00 (moy 0.00) | 0.25–0.60 (moy 0.37) | 0.86–1.00 (moy 0.98) | 0.85–0.97 (moy 0.93) | 0.81–0.97 (moy 0.89) | 0.98–1.00 (moy 1.00) | 0.71–0.87 (moy 0.80) | 11.00–12.00 (moy 11.50) | 1608.00–1894.00 (moy 1790.00) | 0.00–0.00 (moy 0.00) | 6134.00–6720.00 (moy 6562.67) |
| C2 (n=6) | 0.14–0.50 (moy 0.39) | 0.50–0.86 (moy 0.60) | 0.00–0.08 (moy 0.01) | 0.25–1.00 (moy 0.63) | 1.00–1.00 (moy 1.00) | 0.00–0.00 (moy 0.00) | 0.25–0.60 (moy 0.37) | 0.86–1.00 (moy 0.98) | 0.89–0.94 (moy 0.92) | 0.77–0.94 (moy 0.89) | 0.99–1.00 (moy 1.00) | 0.71–0.87 (moy 0.80) | 11.00–12.00 (moy 11.50) | 1608.00–1894.00 (moy 1790.00) | 563.00–833.00 (moy 736.17) | 6134.00–6720.00 (moy 6562.67) |
| C3 (n=6) | 0.23–0.67 (moy 0.48) | 0.33–0.77 (moy 0.52) | 0.00–0.00 (moy 0.00) | 0.00–0.33 (moy 0.15) | 0.57–0.91 (moy 0.70) | 0.09–0.43 (moy 0.30) | 0.00–0.00 (moy 0.00) | 0.00–0.00 (moy 0.00) | 0.93–0.98 (moy 0.95) | 0.92–0.98 (moy 0.95) | 0.91–1.00 (moy 0.95) | 0.93–0.99 (moy 0.96) | 14.00–15.00 (moy 14.83) | 0.00–0.00 (moy 0.00) | 563.00–833.00 (moy 736.17) | 8178.00–8920.00 (moy 8727.33) |
| CO (n=6) | 0.00–0.17 (moy 0.07) | 0.83–1.00 (moy 0.93) | 0.00–0.00 (moy 0.00) | 0.00–0.33 (moy 0.10) | 1.00–1.00 (moy 1.00) | 0.00–0.00 (moy 0.00) | 1.00–1.00 (moy 1.00) | 1.00–1.00 (moy 1.00) | 0.90–0.96 (moy 0.93) | 0.87–0.95 (moy 0.91) | 0.98–1.00 (moy 1.00) | 0.72–0.89 (moy 0.82) | 11.00–12.00 (moy 11.50) | 0.00–0.00 (moy 0.00) | 0.00–0.00 (moy 0.00) | 6134.00–6722.00 (moy 6562.33) |
| CT (n=6) | 1.00–1.00 (moy 1.00) | 0.00–0.00 (moy 0.00) | 0.00–0.00 (moy 0.00) | 1.00–1.00 (moy 1.00) | 1.00–1.00 (moy 1.00) | 0.00–0.00 (moy 0.00) | 0.00–0.00 (moy 0.00) | 0.00–0.00 (moy 0.00) | 0.99–1.00 (moy 1.00) | 0.99–1.00 (moy 1.00) | 0.99–1.00 (moy 1.00) | 0.90–0.97 (moy 0.93) | 14.00–15.00 (moy 14.83) | 0.00–0.00 (moy 0.00) | 0.00–0.00 (moy 0.00) | 5170.00–5582.00 (moy 5481.00) |

CU1 C0: correction ≥ 0,80 ET conservation ≥ 0,90 dans 0/6
CU1 C1: correction ≥ 0,80 ET conservation ≥ 0,90 dans 0/6
CU1 C2: correction ≥ 0,80 ET conservation ≥ 0,90 dans 0/6
CU1 C3: correction ≥ 0,80 ET conservation ≥ 0,90 dans 0/6
CU1 CO: correction ≥ 0,80 ET conservation ≥ 0,90 dans 0/6
CU1 CT: correction ≥ 0,80 ET conservation ≥ 0,90 dans 6/6
CU2 (C2 − C0) : conservation ≥ +0,15 (≥ 5/6 positifs) ET correction ≥ −0,10 ET K3 ≥ −0,03
 C2−C0 [cons] moyenne +0.289, positifs 6/6, valeurs [0.278, 0.353, 0.091, 0.429, 0.25, 0.333]
 C2−C0 [corr] moyenne -0.093, positifs 1/6, valeurs [0.0, 0.0, -0.182, -0.286, 0.077, -0.167]
 C2−C0 [k3] moyenne -0.039, positifs 0/6, valeurs [-0.02, 0.0, -0.08, -0.025, -0.075, -0.035]
 → CU2 non satisfait
CU3 (rejeu, descriptif)
 C2−C1 [cons] moyenne +0.000, positifs 0/6, valeurs [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
 C2−C1 [corr] moyenne +0.021, positifs 1/6, valeurs [0.125, 0.0, 0.0, 0.0, 0.0, 0.0]
 C2−C1 [k3] moyenne -0.007, positifs 2/6, valeurs [0.02, -0.005, 0.05, -0.005, -0.06, -0.04]
 C3−C0 [cons] moyenne -0.007, positifs 1/6, valeurs [-0.056, 0.0, 0.0, 0.0, 0.062, -0.048]
 C3−C0 [corr] moyenne -0.004, positifs 1/6, valeurs [0.0, 0.0, -0.091, 0.143, -0.077, 0.0]
 C3−C0 [k3] moyenne -0.005, positifs 2/6, valeurs [-0.025, 0.01, 0.0, 0.01, 0.0, -0.025]
CU4 détection C1 : rappel moyen 0.369, précision moyenne 0.976 → non satisfait
Validité : CT correction < 0,80 dans 0/6 → CU1 NON INFORMATIF

## Verdicts (critères figés)
- **Validité : CU1 est déclaré non informatif.** CT, la référence sans aucune révision, satisfait CU1 dans 6/6 : correction 1,00, conservation 1,00, K3 1,00. La règle préenregistrée s'applique : la mesure ne distingue pas conserver de réviser.
- **CU1** : C0, C1, C2, C3 et CO à 0/6 ; CT à 6/6. **Non informatif.**
- **CU2** (C2 − C0) : non satisfait.
  - Conservation +0,289 (6/6) : conforme.
  - Correction −0,093 : conforme, juste sous la limite.
  - K3 −0,039 : non conforme.
- **CU3** (rejeu, descriptif) : le rejeu ne change rien, ni localement (C2 − C1 : conservation 0, correction +0,02) ni globalement (C3 − C0 ≈ 0).
- **CU4** (détection C1) : non satisfait. Rappel 0,37, précision 0,98.

## Interprétation
1. **Dans ce monde, un changement d'effet ne rend aucune unité structurellement invalide.**
   - L'adaptation seule des représentations rend toutes les unités touchées de nouveau correctes (CT : 1,00).
   - Toutes les « révisions » observées sont des abandons : 52 % des unités touchées en C0, 60 % en C1/C2, 93 % pour l'oracle CO. Ce sont des pertes inutiles.
   - L'oracle, qui sait exactement quelles unités sont touchées, obtient la pire correction (0,07). Il révise tout ce qui est touché, alors que rien n'avait besoin de l'être.
2. **La révision locale préserve bien les unités non touchées** (C1/C2 : 1,00 contre 0,71 pour la réorganisation globale C0/C3).
   - La consigne ne compte pas cette conservation comme un succès : « Une méthode qui préserve toutes les unités en empêchant leur révision ne constitue pas un succès ». Elle n'est donc pas un résultat en soi.
   - Ici, la question « réviser ou conserver » ne se pose même pas : il n'y a rien à réviser.
3. **Les mesures de détection répondent à la mauvaise question.**
   - Le critère compte comme cibles toutes les unités touchées. Or une unité touchée n'est pas forcément fausse après adaptation.
   - La détection par erreurs isolées (précision 0,98) signale les unités qui produisent encore des erreurs. Le rappel de 0,37 mesure donc surtout le décalage entre « touchée » et « fausse ».
4. **Le rejeu revérifié est sans effet.** Les unités valides ne sont pas menacées par l'adaptation : sans révision (CT), rien n'est perdu.

## Conséquence pour le protocole (proposition, rien n'est lancé)
CONS-UNIT n'a pas testé la révision, parce que le changement du monde ne la rendait jamais nécessaire. Un CONS-UNIT2 devrait comporter des changements qui invalident la **structure** des unités, à préenregistrer séparément :
- motif coupé en deux ;
- deux motifs fusionnés ;
- effet contextuel, qui dépend du voisin.

Dans ces conditions, une unité devient réellement fausse quelle que soit son adaptation. Les cibles de détection seraient alors les unités **fausses après adaptation**, et non les unités « touchées ». CT resterait la référence de validité. Une variante « adapter d'abord, réviser seulement ce qui reste faux » serait ajoutée.

## Limites
Une seule taille de changement (3 motifs) ; 3 rondes de révision ; opérations de révision symboliques (abandon, modification de représentation, subdivision).
