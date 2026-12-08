# PRÉENREGISTREMENT V21 — MLC-S1 G4 : pondération apprise des objectifs intermédiaires — 2026-12-06
Directive « Réorganisation développementale… » §8. Conditions de lancement de G4 posées dans `REPORT_V21_MLCS1GEN.md` : G2 et G3 en échec partiel → remplies.
Rédigé **avant** toute mesure G4 ; les seuls essais préalables sont un essai de fumée de 50 mises à jour (graine 99, non analysé) et les contrôles techniques (`mlcs/g4/selftest-mlcs1g4.txt`, 11/11).
`PREREGISTRATION_V21_MLCS1GEN.md` reste inchangé ; G4 est un protocole indépendant qui réutilise les mêmes instrument, modèle, têtes et flux de données.

## Mécanisme (code `fr.rcrn.icl.MlcS1G4`, classes `/tmp/icl-rel48`)
- Modèle et têtes identiques à G2 : une tête par décalage k = 1…23, à toutes les positions, cibles = jetons passés.
- Contribution auxiliaire totale fixée à 0,5 et normalisée par Σα des décalages actifs. Si α est uniforme, la perte est identique à G2 (contrôle).
- **G4** : α = softmax(s/τ), avec τ = 0,05 fixé a priori.
  - s_k est la moyenne mobile (0,8) de cos(∇_tronc L_k, ∇_tronc L_réponse).
  - Mesure toutes les 25 mises à jour, sur 8 épisodes d'entraînement frais (flux aléatoire séparé). La mesure ne modifie pas les poids.
  - Un objectif est favorisé s'il pousse les paramètres partagés dans la direction qui réduit la perte de la tâche principale. Il n'y a ni choix de positions ni connaissance du circuit.
- **G4e** (contrôle « prédictions faciles ») : α = softmax(−L̄_k / 0,25), qui favorise les décalages de plus faible perte.
- **FIX:k1,k2** (contrôle causal) : décalages fixés, α uniforme sur la liste.
- **Aucune partition d'évaluation ni confirmatoire** ne sert à apprendre α. Les évaluations np3–5 (ensembles fixes, graines 103–105) et np6–7 ne sont jamais vues par la mesure.

## Références conservées
G0 (sans auxiliaire), G1 (décalages manuels), G2 (tous), G3 (2 aléatoires), code `MlcS1Gen` inchangé.
- **Graines 1–3** : exécutions de `REPORT_V21_MLCS1GEN.md`, réutilisées. Mêmes graines d'initialisation et de flux, code déterministe ; G4 avec la graine s a l'initialisation et le flux de G2 avec la graine s.
- **Graines 4–6** : nouvelles exécutions de G0, G1, G2, G3, G4 et G4e. La variabilité entre graines observée dans GEN rend 3 graines insuffisantes.

## Phase 1 — 24 exécutions (PC distant)
- G4 et G4e : graines 1–6. G0, G1, G2, G3 : graines 4–6.
- 6 000 mises à jour, lot de 32, évaluation toutes les 250. Maîtrise stable : np3–5 ≥ 0,95 sur 2 évaluations consécutives ; censure à 6 000.

## Critères (6 graines appariées)
- **P1 (accélération par rapport à G0)** : G4 atteint la maîtrise stable dans 6/6 graines, et le rapport (mises à jour G4 / G0 censuré) est ≤ 0,5 dans au moins 5/6 graines.
- **P2 (apport de la pondération par rapport à G2)** : médiane des rapports G4/G2 ≤ 0,75, et G4 plus rapide que G2 dans au moins 5/6 graines.
- **P3 (pas des prédictions faciles)** : les deux conditions suivantes sont requises.
  - Médiane des rapports G4/G4e ≤ 0,75.
  - Corrélation finale α ~ (−perte), en médiane sur les graines, < 0,5.
  - Si P1 est satisfait mais pas P3, l'accélération est attribuée à la facilité, pas à la sélection d'objectifs utiles.
- **Coût complet rapporté** : mises à jour, temps, cibles auxiliaires et passes de mesure (8 × 24 passes toutes les 25 mises à jour, soit environ +24 %). Le **temps de calcul jusqu'à la maîtrise** est comparé à G0 et G2, à titre descriptif.
- **Descriptif** :
  - trajectoire de α ; masse de α sur k ∈ {1, 2} (les décalages exploités par G1) ;
  - interventions sur le circuit et sondes clé/valeur ;
  - np6–7 : l'accélération n'est **pas** une généralisation.

## Phase 2 — contrôle causal (conditionnel)
- **Condition de lancement** : la masse des 2 décalages de plus fort α final est ≥ 0,30 dans au moins 4/6 graines G4.
- **Conditions** :
  - FIX:top2(s) : les 2 décalages de plus fort α final de G4, graine s ;
  - FIX:rand2(s) : 2 décalages distincts tirés par `Random(s)` dans 1…23, hors top2(s).
  - Initialisation et flux : graine s + 100, donc une initialisation différente de celle qui a produit la sélection.
- **Critère** : médiane des rapports FIX:top2 / FIX:rand2 ≤ 0,5 (censure à 6 000). Les objectifs sélectionnés contribuent alors causalement à la progression de la tâche principale, au-delà du fait d'avoir 2 objectifs.

## Arrêts
- Défaut technique (NaN, α non normalisé) → arrêt et erratum.
- **Pas de recherche de τ ni de fréquence de mesure sur les résultats**. Une variante exigerait un nouveau préenregistrement.
- S2–S5 restent fermés quel que soit le résultat (§9 de la directive : la généralisation est traitée séparément).
