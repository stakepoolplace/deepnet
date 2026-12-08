# PRÉENREGISTREMENT V21 — DEV-SEG : régimes développementaux D0–D3 sur l'instrument SEG-04 — 2026-12-06
Directive « Réorganisation développementale… » §4. Rédigé avant toute exécution.
- Code `Seg06.dev`. Contrôles 12/12 :
  - mêmes éléments et mêmes expositions dans D0–D3 ;
  - D1 non décroissant ;
  - adjacences D2/D3 à 100 %, D0 à 0 %.

## Expériences (contenu identique dans tous les régimes)
- 4 000 triplets fixes, K = 1–6. Chaque triplet a un état initial commun et comprend :
  - **base** ;
  - **variante** : mêmes motifs, autres réalisations, même conséquence ;
  - **contraste** : un mot remplacé par un motif d'effet différent.
- 3 000 mises à jour × 32 = 96 000 = 8 époques exactes. Expériences T2 en ligne (16 par mise à jour), même loi pour tous les régimes.
- **Différence avec SEG-04** : les flux d'entraînement vont jusqu'à K = 6, contre 4. Les longueurs entièrement inédites sont K = 8 et 10.

## Régimes (seule l'organisation change)
- **D0** : éléments mélangés à chaque époque.
- **D1** : curriculum progressif, avec tous les éléments de toutes les époques triés par longueur.
- **D2** : répétition avec variation, base et variante adjacentes (même lot).
- **D3** : comparaison d'expériences apparentées, base et contraste adjacents.
- Le contenu informationnel est identique par construction. Aucun régime n'ajoute d'information.

## Bibliothèques
- **S2** : proposition statistique + sélection unique, comme SEG-04, autonome. Les régimes peuvent influencer la sélection.
- **S4** : mots exacts, privilégié, pour isoler l'effet sur la composition.
- Unités (initialisation, monde) : (1, 17), (2, 3), (3, 5), (4, 17), (5, 3), (6, 5). 4 régimes × 2 bibliothèques × 6 = 48 exécutions.

## Mesures
- Exactitude à K exact 1, 2, 3, 4, 6 (vu) et 8, 10 (inédits), pour les 3 parenthésages.
- Profondeur d'arbre ≤ 4, 5–6 et ≥ 7.
- T3_BUDGET8, F1, vrais mots actifs (S2), substitution.

## Critères (6 unités appariées par bibliothèque)
- **Effet d'un régime Dx (x = 1, 2, 3) par rapport à D0** sur la **généralisation en longueur** (moyenne de K8 et K10, parenthésage aléatoire) : Δ moyen ≥ 0,05 et ≥ 5/6 unités positives. Évalué séparément pour S2 et S4.
- **Pour S2 seulement** :
  - **segmentation** : T3_BUDGET8, Δ ≥ 0,05 et ≥ 5/6 ;
  - **sélection** : vrais mots actifs, différence rapportée.
- Un effet de D1 sur la profondeur ≥ 7 sans effet sur K8/K10 est rapporté comme descriptif.
- **Limite** : l'accélération ou un meilleur score dans la distribution d'entraînement ne constitue pas une généralisation. Seules K8 et K10 sont inédites.

## Arrêts
- Pilote borné. Pas de variation du nombre d'époques ni de K_max sur les résultats.
- Si aucun régime n'a d'effet, la conclusion est « organisation sans effet détecté à contenu identique, dans cet instrument ». Ce n'est pas une réfutation générale.
