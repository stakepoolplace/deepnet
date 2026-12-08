# Proposition V21 — abstraction fonctionnelle récursive (ABS-01) : première architecture à deux niveaux

Statut : **proposition, rien implémenté ni entraîné.** Sources : STUDY_V21_GW_ABS_DIST.md (RNP : programmes hiérarchiques à profondeur fixée ; Digging Deeper : porte parent→enfant, deux niveaux testés seulement ; « Functional Abstraction Models » **non vérifié, non exploité**). Les mécanismes ci-dessous sont des extrapolations nôtres.

## 1. Question
Un réseau peut-il transformer une suite d'opérations élémentaires en une unité de niveau 1 qui (a) compresse la suite, (b) conserve ce qui détermine son effet, (c) se réutilise dans des compositions inédites, sans que les frontières ni les compétences soient données ? Une suite fréquente n'est pas supposée être un concept.

## 2. Instrument minimal (à auditer avant tout entraînement)
Monde séquentiel fini : état s ∈ Z_n^k (par ex. n=6, k=2) ; primitives élémentaires p ∈ P (|P| ≈ 8 : incréments/échanges/permutations de composantes). Un *macro-motif* est une suite de 2–4 primitives dont l'effet net est une transformation T ∈ 𝒯. Entrée : trajectoire (suite de primitives) + état initial ; cible : état final (conséquence), pas la trajectoire.
- **Trajectoires équivalentes** : plusieurs suites distinctes (commutations, annulations a·a⁻¹ insérées, détours) donnent le même T ; **trajectoires ressemblantes à effets différents** : suites à distance d'édition 1 donnant des T distincts. Ces deux familles servent de sondes : un code qui reconstruit la trajectoire sans fusionner les équivalentes ni séparer les ressemblantes n'a pas abstrait fonctionnellement.
- **Composition inédite** : macro-motifs (T_i, T_j) jamais vus ensemble ; réutilisation = exactitude sur T_j∘T_i après acquisition séparée de T_i et T_j. Fréquence : les motifs fréquents-mais-non-fonctionnels (parasites contigus sans effet cohérent) sont inclus comme leurres.
- Audit : identifiabilité (l'état final détermine la cible), bornes de références (oracle, rejouer la trajectoire primitive par primitive, mémoriser par trajectoire), absence de raccourci par la longueur ou la position, équilibre.

## 3. Architecture A (deux niveaux, apprentissage conjoint)
Niveau 0 : encodeur de primitives (jetons) et état. Niveau 1 : **unités candidates** U (K slots appris) obtenues par attention de pooling sur segments **dont les frontières ne sont pas données** (poids appris par segment : une porte de « fermeture » apprise par position, entraînée par la perte de conséquence, avec un coût de longueur de code optionnel). Une unité contient (i) un code compact z_u (dimension d ≪ somme des primitives) et (ii) un *opérateur latent* appliqué à l'état (FiLM de z_u, comme MEM-01) : l'unité est donc exécutable, pas seulement décodable. Niveau 2 (extension, non initiale) : les z_u deviennent les entrées d'un nouveau niveau. Influence ascendante (les unités lisent les primitives) et descendante (cross-attention primitives ← unités, optionnelle comme CNet3 mode B) ; entraînement conjoint des deux niveaux, aucune orthogonalité imposée entre z_u (partage de structure permis).
Perte : prédiction de la **conséquence** (état final) à travers le chemin compressé ; perte de reconstruction de trajectoire optionnelle (contrôle seulement) ; pénalité de compression douce.

## 4. Conditions A0–A4 (+ contrôle privilégié)
A0 sans abstraction (séquence élémentaire, Transformer plat) ; A1 regroupement de taille fixe (m primitives/unité) ; A2 regroupement dynamique appris (portes de fermeture) ; A3 = A2 + perte de conséquence appliquée uniquement via le chemin compressé (goulot imposé) ; A4 = réutilisation des unités A3 dans des compositions inédites (unités gelées / affinées, avec contrôle d'ablation d'unité) ; **A★ frontières exactes fournies** (contrôle privilégié, non interprétable comme découverte).
Mesures : compression (longueur de code / longueur de trajectoire), exactitude des conséquences (IID, motifs inédits, compositions inédites), fusion des trajectoires équivalentes (distance de code), séparation des ressemblantes, coût de calcul, stabilité des unités entre graines et au cours de l'entraînement (alignement par comportement, pas par géométrie), composition de ≥ 2 unités, greffes causales d'unités (remplacement d'une unité par celle d'un autre motif, strict).
Seuils préenregistrés à fixer avant ABS-01 : évaluabilité (conséquence IID ≥ 0,95), fusion (distance équivalentes < ressemblantes dans ≥ 90 % des paires), composition ≥ 0,90, A3 − A2 ≥ 0,05, A2 − A1 ≥ 0,05.

## 5. Intégration prévue (indépendante, activable/désactivable)
Le niveau 1 peut proposer ses unités au GlobalWorkspace (GW-01) comme lignes de proposition ; la réflexion continue (LatentReasoning) peut manipuler les unités ; la mémoire épisodique stocke les trajectoires et leurs conséquences. Aucune de ces intégrations n'est évaluée ici.
## 6. Prochaines étapes (hors lancement)
Implémenter l'instrument et son audit ; tester techniquement la porte de fermeture et la compression ; préenregistrer ABS-01 ; ne lancer qu'après GW-01 étape A (budget borné, pas de lancement simultané).
