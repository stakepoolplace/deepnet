# Préenregistrement V21 — MLC-S1 : répétition et variation des expériences (pilote, M0–M5)
Rédigé avant toute exécution (essai technique à 8 mises à jour, graine 99, hors analyse). Diagnostic préalable : `REPORT_V21_MLCS1_DIAG.md` (échec = formation d'un circuit en deux étapes ; liaison OU clé fournie suffit).
Hypothèse : l'apprentissage est bloqué quand plusieurs mécanismes interdépendants doivent émerger d'une seule erreur finale ; des observations qui rendent une étape utile avant la maîtrise du circuit débloquent l'apprentissage.
## Instrument et pertes
Code `MlcS1Rep`. Format MLC-S S1 : BOS (w = c ;)×np QRY w ANS → c ; np ∈ 2–5 à l'entraînement. **Pertes communes à tous les bras** : réponse finale + 0,5 × prédiction des couleurs observées dans le contexte, à la position de « = » (objectif d'observation, auto-supervisé). Toutes les paires, y compris les distractrices, sont présentées le même nombre de fois ; la paire interrogée est tirée au hasard. La fréquence et la position ne désignent donc pas la réponse.
## Bras (2 000 mises à jour, lot 32, épisodes tous uniques ; graines d'initialisation 1–3 ; flux d'épisodes tiré par graine)
| Bras | présentation | information ajoutée | jetons/épisode (≈) |
|---|---|---|---|
| M0 | unique | — | 17,7 |
| M0L | unique + remplissage | — (contrôle de longueur = M1/M2) | 32,3 |
| M1 | 2 présentations, même ordre | répétition identique | 32,3 |
| M2 | 2 présentations, ordre permuté | répétition dans des contextes variés | 32,3 |
| M3 | unique | objectifs intermédiaires construits depuis les observations : à chaque couleur, prédire le jeton deux positions avant ; à ANS, prédire le jeton précédent (poids 0,5 ; décalages choisis par le concepteur) | 17,7 |
| M4 | unique | ORACLE : liaison mot→couleur fournie | 17,7 |
| M5 | unique | ORACLE : clé interrogée fournie à ANS | 17,7 |
## Critères (évaluation au format S1 de MLC-S, présentation unique, 300 épisodes par np)
- **Maîtrise de S1** : ≥ 0,95 à np = 3, 4 et 5, dans ≥ 2/3 graines.
- **Contrastes principaux** (moyenne np 3–5 à 2 000 maj. ; Δ ≥ 0,10 et séparation des graines min > max) : **C1 : M2 vs M0** ; **C2 : M3 vs M0**. Descriptifs : M1 vs M2 (raccourci positionnel), M0L vs M0 (longueur), M4/M5 (localisation).
- **Circuit** (pour tout bras qui maîtrise S1) :
  - clé changée → suit ≥ 0,90 ;
  - liaison interrogée changée → suit ≥ 0,90 ;
  - autre liaison changée → réponse inchangée ≥ 0,95 ;
  - permutation des paires → inchangée ≥ 0,95.
  L'échange d'activations par couche est descriptif. Les cartes d'attention ne sont pas un critère.
- Aucune reprise de S2–S5 avant satisfaction du critère de maîtrise. Aucune extension sans nouveau préenregistrement.
