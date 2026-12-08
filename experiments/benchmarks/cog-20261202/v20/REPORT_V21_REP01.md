# REPORT V21 REP-01 — réplication du rejeu comme consolidation (21 exécutions, 7 conditions × 3 graines)

Statut : exploratoire préenregistré (`PREREGISTRATION_V21_REP01.md`, gel `freeze-rep01.txt`). Chaîne de 4 acquisitions successives (IDENT, REL_ID, NONID_D1, NONID_E1), budget fixe 1500 pas/étape. Tableau complet : `rep01/ANALYSE.md`. Aucune combinaison avec EWC ni MEM-01.

| condition | moyenne anciennes (A,B,C) | stockage (doubles) | exemples neufs | nouvelle ≥ 0,97 à chaque étape |
|---|---|---|---|---|
| E0F (sans rejeu) | 0,394 | 0 | 192000 | 3/3 |
| R50 | 0,722 | 1650 | 120000 | 0/3 |
| R200 | 0,934 | 6600 | 120000 | 1/3 |
| R1000 | 0,982 | 33000 | 120000 | 1/3 |
| R1000f10 (fréquence réduite) | 0,947 | 33000 | 178500 | 3/3 |
| R1000d100 (diversité réduite) | 0,867 | 33000 | 120000 | 0/3 |
| J (conjoint, référence) | 0,990 | 0 | 0 | 0/3 |

## Lecture
- L'oubli sans rejeu est reproduit à 3 graines (A 0,105, B 0,136).
- La rétention croît de façon monotone avec le nombre d'exemples stockés (50 → 0,72 ; 200 → 0,93 ; 1000 → 0,98) : R1000 approche le conjoint (0,99) avec 33000 doubles stockés.
- Diversité : à stockage égal (1000), réduire la diversité à 100 exemples distincts dégrade (0,867 contre 0,982) — la diversité compte plus que le nombre de relectures. Fréquence : relire moins (f10) coûte −0,035 de rétention mais conserve l'acquisition de la nouvelle tâche (3/3) ; compromis plasticité/stabilité observé, à budget de pas égal.
- Coût : à budget de mises à jour égal, le rejeu consomme des pas sur l'ancien : l'acquisition de la nouvelle tâche au seuil 0,97 à chaque étape n'est tenue que 0–1/3 pour R50–R1000 (la dernière tâche reste à 0,976–0,987 ; le seuil intermédiaire est manqué à l'étape 2).
- Temps ≈ identique (1220–1390 s).

## Limites
Un instrument, 3 graines, 4 acquisitions ; budget de pas fixé (pas d'égalisation du nombre d'exemples neufs : indiqué en colonne). Non évalué : rejeu + EWC/MEM-01 (interdit par la consigne). Ce résultat réplique le plafond du rejeu d'EWC-01 ; il ne dit rien de la plausibilité cognitive.
