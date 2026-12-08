# REPORT V21 — MLC-S1 : diagnostic de récupération associative — 2026-12-06
Plan fixé avant les exécutions des bras : `mlcs/S1diag/PLAN.md` (`freeze.txt`). Code `MlcS1Diag`. Graine 1, 2 000 mises à jour (budget de MLC-S), np ∈ 2–5 à l'entraînement, évaluation np = 1–6 (300 épisodes). Journaux `mlcs/S1diag/`. Exploratoire, diagnostic.

## Contrôles et références
- **Solveur exact** : 1,000 pour tout np. Son exactitude ne dépend pas du nombre de paires.
- **Références sans liaison** (`refs.txt`), « couleur présente au hasard » : np=2 0,58, np=3 0,43, np=4 0,38, np=5 0,33. **Le S1 de MLC-S (0,38–0,47 pour np = 3–4) coïncide avec cette référence** : le modèle copiait une couleur présente sans lier le mot à sa couleur.
- **Surapprentissage** de 32 épisodes : 32/32 en 400 mises à jour. La mémorisation fonctionne, il n'y a pas de défaut de code ou de perte.
- **Masque causal** : écart nul à ANS quand un jeton futur est ajouté.

## Bras
| Bras (ce qui est FOURNI) | np2 | np3 | np4 | np5 | np6 (jamais vu) | 1re maîtrise |
|---|---|---|---|---|---|---|
| TF (rien ; référence MLC-S) | 0,56 | 0,46 | 0,44 | 0,38 | 0,35 | non (2 000) |
| TF sans encodage positionnel | 0,57 | 0,48 | 0,43 | 0,41 | 0,34 | non |
| TF + liaison mot→couleur | 1,00 | 1,00 | 1,00 | 1,00 | 0,35 | ≤ 1 000 |
| TF + identification de la clé (mot interrogé à ANS) | 1,00 | 1,00 | 1,00 | 1,00 | 0,82 | ≤ 1 000 |
| TF + les deux | 1,00 | 1,00 | 1,00 | 1,00 | 0,67 | ≤ 500 |
| KV (récupération clé-valeur explicite) | 1,00 | 1,00 | 1,00 | 1,00 | 1,00 | ≤ 500 |
| TPR (liaison et lecture bilinéaire, composants BIND-01) | 1,00 | 1,00 | 1,00 | 1,00 | 1,00 | ≤ 500 |
| TF 6 000 mises à jour (budget) | voir addendum ci-dessous (np3 0,867 ; np4 0,823 ; np5 0,730 ; np6 0,337 à 6 000) | | | | | |

## Audits (TF de référence, après 2 000 mises à jour ; sondes linéaires a posteriori, np = 4)
| Couche | mot interrogé décodable à ANS (hasard 0,10) | mot lié décodable à la couleur | couleur correcte à ANS | attention ANS → couleur correcte / autres couleurs |
|---|---|---|---|---|
| 0 | 0,39 | 0,18 | 0,43 | 0,148 / 0,143 |
| 1 | 0,28 | 0,20 | 0,41 | 0,124 / 0,125 |
| 2 | 0,26 | 0,23 | 0,37 | 0,126 / 0,136 |
| 3 | 0,29 | 0,24 | 0,33 | 0,099 / 0,101 |

Comparaison :
- **TF + clé fournie** : à la couche 1, l'attention se porte sur la couleur correcte (0,83 contre 0,015 pour les autres), et le mot lié est décodable à la couleur à 1,00. Le modèle a construit la liaison lui-même.
- **TF + liaison fournie** : le mot interrogé est décodable à ANS à 1,00, et l'attention sélective atteint 0,34 contre 0,03. Le modèle a construit l'identification de la clé.

Gradients : les normes initiales (≈ 10–30 par bloc, écrêtées à 1) diminuent pendant le plateau sans s'annuler (0,7–1,4). Pas d'évanouissement ni d'explosion.

## Localisation
- **L'échec de S1 n'est ni un défaut d'instrument, ni un problème de mémoire ou de capacité, ni l'encodage positionnel.** La sélection, la liaison et la transmission sont chacune apprenables dès que l'**une** des deux opérations préparatoires est fournie : (a) amener l'identité du mot interrogé à la position de réponse ; (b) lier chaque couleur au mot qui la précède deux jetons plus tôt.
- **Le modèle de référence ne forme aucune des deux.** Chacune n'est récompensée que si l'autre existe : un circuit en deux étapes dont aucune étape seule ne réduit la perte, d'où le plateau. Cela correspond au plateau connu de formation des têtes d'induction.
- **La récupération fournie (KV, TPR) résout tout**, y compris np = 6. Les mécanismes de récupération **fournis** doivent donc être distingués des mécanismes **appris** : seul l'apprentissage du circuit pose problème.

## Suite proposée (non lancée ; à préenregistrer si accepté)
Un signal qui récompense une étape seule, **sans information privilégiée** :
- **Répétition de paires dans le contexte.** Une même paire répétée rend la couleur prédictible par la perte de prédiction du jeton suivant sur le contexte. Le circuit d'induction peut se former sur une perte auxiliaire auto-supervisée.
- **Curriculum sur le nombre de paires.** Il est peu susceptible d'aider seul, puisque np = 1 se résout par copie sans liaison. À tester seulement associé au point précédent.

Critère S1 maintenu (≥ 0,95 à np = 3–5). S2–S5 non repris.


## Addendum (TF6k terminé, 2026-12-06) : sensibilité au budget, correction de la localisation
Le même TF (graine 1) prolongé à 6 000 mises à jour :

| mises à jour | np2 | np3 | np4 | np5 | np6 |
|---|---|---|---|---|---|
| 1 500 | 0,503 | 0,447 | 0,420 | 0,330 | 0,297 |
| 3 000 | 0,640 | 0,490 | 0,470 | 0,343 | 0,313 |
| 4 500 | 0,993 | 0,823 | 0,743 | 0,647 | 0,320 |
| 6 000 | 1,000 | 0,867 | 0,823 | 0,730 | 0,337 |

- **Transition tardive entre 3 000 et 4 500 mises à jour.** C'est le profil classique d'un plateau puis d'une formation de circuit. Le plateau de MLC-S (2 000 mises à jour) ne signifie donc **pas** que le circuit est inapprenable par le TF de référence : il dépend du budget pour une graine. Le critère S1 (≥ 0,95 à np 3–5) n'est pas atteint à 6 000, et np6 (hors distribution d'entraînement) reste au niveau du hasard.
- Audit à 6 000 :
  - mot interrogé décodable à ANS dès la couche 0 (0,93) ;
  - couleur correcte décodable à ANS à partir de la couche 1 (0,77–0,80) ;
  - attention ANS → couleur correcte 0,42–0,43 aux couches 1–2, contre 0,09 vers les autres couleurs. Ce n'est qu'indicatif : les cartes d'attention ne sont pas un critère.
  - La sonde « mot lié à la couleur » reste ≈ 0,5 : la liaison n'est pas lisible linéairement à la position de la couleur. Le circuit formé passe vraisemblablement par une autre voie (récupération par contenu à ANS). Non établi.
- **Correction de la localisation ci-dessus.** « Aucune étape seule ne réduit la perte, d'où le plateau » décrit un **plateau long** et non un blocage. Les conditions avec étape fournie l'éliminent (≤ 1 000 mises à jour). La conclusion « le modèle de référence ne forme aucune des deux opérations » ne vaut qu'**à 2 000 mises à jour**.
- Conséquence pour le pilote MLC-S1 (M0–M5, 2 000 mises à jour, préenregistrement figé et inchangé) : à ce budget, M0 est attendu sur le plateau. Les contrastes C1/C2 mesurent donc une **accélération** de la formation du circuit, pas la différence entre possible et impossible. Une graine, un seul prolongement : exploratoire.
