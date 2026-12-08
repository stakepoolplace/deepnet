# V20 — Proposition expérimentale indépendante : composition d'opérations relationnelles (NON EXÉCUTÉE)

Statut : proposition. Aucun entraînement lancé, aucun code d'entraînement écrit. À valider avant tout préenregistrement. Indépendante de R-B (aucune architecture à objets requise) ; jeux ARC réservés, split de test du générateur et cogd non utilisés.

## 1. Hypothèse
Une opération apprise sur certaines relations (p. ex. l'inversion) peut être réutilisée sur une relation avec laquelle elle n'a jamais été associée à l'entraînement : le réseau a alors extrait l'opération comme une transformation séparable de la relation, et non une table (relation, opération) → réponse.
Hypothèse nulle : le réseau apprend une fonction par cellule (relation × opération) ; il réussit les cellules vues et reste au hasard sur les cellules tenues à part.

## 2. Monde (dérivé de Rel, valeurs ordinales 0–9 par propriété ; valeurs 10–14 pour les tests de valeurs inédites)
Entrée : deux objets x, y (trois propriétés : couleur, forme, taille), un jeton de relation, un jeton d'opération, [un second jeton d'opération pour les chaînes], jeton de requête ; sortie : OK/FAIL.
- Relations élémentaires (6) : EQ_p « x et y ont la même valeur sur la propriété p » ; LT_p « valeur de x sur p < valeur de y » (p ∈ couleur, forme, taille ; l'ordre est celui des indices de valeur, jamais fourni autrement que par les exemples).
- Opérations élémentaires (3) : ID ; NEG (inversion du résultat) ; SWP (échange des arguments : sens uniquement pour LT_p, identité pour EQ_p). Chaîne NEG∘SWP (niveau L4).
- Jetons : relations et opérations sont des symboles arbitraires, aucun opérateur logique n'est fourni (pas de ET/NON/échange câblé, pas de comparaison pré-calculée, pas de drapeau de correspondance). Les identités des jetons sont tirées au hasard par graine (renommage cohérent, contrôle d'invariance).

## 3. Cellules tenues à part (grille 6 relations × 3 opérations)
Contraintes de conception, vérifiées par un audit avant l'entraînement :
1. Chaque relation est vue avec ID (relations élémentaires apprises) ; chaque opération est vue avec ≥ 2 autres relations (opérations élémentaires apprises).
2. Niveau L1 (cellule tenue à part) : (EQ_taille, NEG), (LT_couleur, SWP) et (LT_forme, NEG) absentes de l'entraînement ; leur relation et leur opération sont vues ailleurs.
3. Niveau L2 (relation vue uniquement sous ID) : LT_taille n'apparaît qu'avec ID ; ses cellules NEG, SWP, NEG∘SWP sont évaluées.
4. Niveau L3 : cellules L1/L2 avec valeurs inédites (10–14, embeddings jamais entraînés).
5. Niveau L4 : chaînes NEG∘SWP sur des relations pour lesquelles ni NEG∘SWP ni la paire d'opérations n'ont été vues ensemble.
6. Libellé tiré en premier (P(OK)=0,50 par cellule, par relation et par opération) ; x, y construits pour le satisfaire (génération constructive, comme RelFact) ; aucune dépendance de la réponse au nombre de propriétés égales ou aux valeurs absolues hors de la relation.

## 4. Pourquoi la mémorisation ne suffit pas
- Une cellule tenue à part n'a jamais été vue : la table (relation, opération) → réponse n'offre aucune information (borne : 0,50).
- Références calculées, sans entraînement de réseau : « table des cellules » 0,50 ; « modèle à facteurs » (relation seule, opération seule, additifs sur les logits) : à calculer pour savoir si un prédicteur factorisé simple suffit (le cas échéant, le consigner ; l'additivité ne résout pas NEG sans interaction).
- Sondes contrefactuelles : mêmes x, y — (r, ID) et (r, NEG) donnent des réponses opposées ; pour LT_p avec x≠y, (r, ID) et (r, SWP) opposées ; accuracy jointe sur ces paires (modèle qui ignore l'opération = 0).
- Contrôle d'indépendance à l'identité : renommage cohérent des jetons de relation/opération entre graines.
- Contrôle de répartition : mêmes exemples d'entraînement avec un mélange complet vs un curriculum (relations d'abord, opérations ensuite) — pour séparer enrichissement et ordre.

## 5. Mesures (par niveau L0–L4, 3 graines minimum)
Exactitude ; sonde contrefactuelle jointe ; écart vue/tenue-à-part ; sensibilité à la valeur (nouvelles valeurs) ; transfert d'opération (NEG appris sur EQ → LT) mesuré par le coût d'adaptation (exemples nécessaires pour atteindre 0,9 sur une cellule tenue à part, tous les autres poids figés vs dégelés) ; réutilisabilité d'une opération : une même sonde linéaire sur la représentation de la dernière couche entraînée sur NEG×relations vues prédit-elle NEG×relation tenue à part (au-delà du hasard) ?

## 6. Budgets et critères à préenregistrer (propositions)
- Architecture de référence : SequenceTransformer d=64, 3 couches (A plate), 100 000 – 150 000 exemples, 3 graines ; aucune autre architecture dans ce lot.
- Évaluabilité : exactitude L0 ≥ 0,90 et sonde jointe L0 ≥ 0,70 dans ≥ 2 graines sur 3 ; sinon « non évaluable » (la composition ne peut pas être testée si les éléments ne sont pas appris).
- Composition démontrée au sens faible : L1 ≥ 0,80 et sonde jointe L1 ≥ 0,50 dans 3 graines ; au sens fort : L2 et L3 aussi ; L4 = composition d'opérations.
- Mémorisation : L1 ≤ 0,60 avec L0 ≥ 0,90 → mémorisation par cellule (échec de composition, pas d'échec d'apprentissage).
- Un résultat ne vaut que si les contrôles (renommage, mélange vs curriculum) ne le contredisent pas.

## 7. Risques
Des relations ordonnées (LT) peuvent être résolues par comparaison de position de valeur sans abstraction de l'opération ; NEG peut s'implémenter comme inversion du logit final : c'est justement une opération réutilisable (à ne pas disqualifier, mais à nommer). L'échange SWP n'a pas d'effet sur EQ (tester seulement via LT). Le résultat négatif ne dirait rien sur d'autres architectures.
