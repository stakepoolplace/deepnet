# V20 — Phase 3 : préparation d'architectures conceptuelles incrémentales (PROPOSITION, rien n'est implémenté ni entraîné)

Cible à long terme (non construite) : Transformer à hiérarchie récursive de concepts multidimensionnels — regroupements dynamiques de tokens en unités apprises, prédiction autorégressive à plusieurs niveaux, embeddings conceptuels projetables en sous-espaces, activation contextuelle des sous-espaces, cross-attention entre niveaux, réutilisation compositionnelle, concepts d'actions/transformations/états. Cette note isole les briques ; chacune exige son propre préenregistrement et n'est lancée que si l'instrument (PREREGISTRATION_V20_COMP.md) est évaluable pour la référence plate.

## 0. Ce que l'instrument actuel peut et ne peut pas tester
Il teste si un modèle apprend l'**opération comme transformation séparable de la relation** (cellules relation × opération tenues à part, disposition fixe, vocabulaire contrôlé). Il ne teste **pas** le regroupement de tokens (la disposition est fixe : les unités sont déjà alignées), ni la prédiction multi-niveaux, ni la récursion (profondeur d'une seule opération, sauf extension L4 NEG∘SWP non implémentée). Pour les briques G/P/X/H, il faudra des extensions de l'instrument (unités à longueur variable, chaînes d'opérations, hiérarchies de relations), chacune validée comme l'instrument actuel (oracle, références, fuites) avant tout modèle.

## 1. Échelle de briques (une hypothèse, une expérience, un contrôle par brique)
| Brique | Hypothèse falsifiable | Ajout minimal | Contrôles (budgets comparables) | Mesure de la réutilisation abstraite |
|---|---|---|---|---|
| **G** regroupement | Un regroupement appris de tokens en unités (sans que l'indice du groupe soit fourni par la séquence) améliore COMP/CF_COMP à IID égal | pooling appris par attention sur segments candidats (longueurs variables, unité = relation et opération) | plat à paramètres égaux ; regroupement aléatoire ; regroupement fourni (prédisposition, nommée comme telle) | l'unité apprise est-elle la même sous renommage et sous disposition ? |
| **P** prédiction du concept suivant | La perte auxiliaire de prédiction de l'unité suivante (au niveau abstrait) améliore la composition | tête de prédiction sur les unités de G, cible = unité du pas suivant | même architecture avec perte auxiliaire sur cibles mélangées ; même calcul | la perte aide-t-elle COMP, ou seulement IID ? |
| **S** sous-espaces | Projeter l'unité dans plusieurs sous-espaces (relation, opération, valeur) activés par le contexte sépare opération et relation | k projections apprises + porte contextuelle | k projections à dimension totale égale sans porte ; sous-espaces permutés | les sous-espaces sont-ils échangeables (échange d'activation) : remplacer l'opération d'un exemple par celle d'un autre change la réponse comme prévu |
| **X** cross-attention inter-niveaux | Un niveau supérieur qui lit les unités d'un niveau inférieur (et inversement) améliore la composition | cross-attention niveau haut ← niveau bas (puis bas ← haut) | attention classique sur tokens à calcul égal ; cross-attention aléatoire (clés permutées) | ablation de la cross-attention : dégradation ciblée sur COMP ? |
| **H** hiérarchie récursive | Une opération réutilisée à plusieurs niveaux (poids partagés) compose des opérations (NEG∘SWP, r(r(x,y),z)) | application répétée de la même brique | profondeur égale à poids non partagés ; même calcul | coût marginal de profondeur ; transfert vers des chaînes plus longues |
Ordre : G → P → S → X → H, **une seule brique ajoutée à la fois**, chaque ajout comparé à la référence plate et au contrôle de la brique précédente.

## 2. Contrôles obligatoires communs
- Mêmes paramètres (±5 %), mêmes exemples et pas d'optimisation, même longueur de séquence/calcul (jetons inertes si nécessaire), mêmes partitions C1–C4 et graines ; renommage cohérent (`ren`) ; partitions réservées et jeu de test réservé jamais utilisés pour ajuster.
- Contrôle « brique aléatoire » (structure équivalente non informative) pour séparer l'effet de capacité et de longueur de celui de la structure.
- **Prédispositions consignées** : tout ce que la structure fournit (groupes, sous-espaces, niveaux) est listé ; aucune découverte autonome n'est revendiquée si le groupement est fourni.

## 3. Ce qui constituerait une représentation abstraite réutilisable (et pas seulement une meilleure exactitude)
1. **Composition inédite** : cellules tenues à part (COMP, CF_COMP) et, après extension, chaînes d'opérations inédites.
2. **Réutilisation causale** : échange d'unités/sous-espaces entre exemples (activation patching) qui fait changer la réponse comme l'oracle le prédit ; ablation ciblée.
3. **Transfert d'une opération** : coût d'adaptation (exemples pour atteindre 0,9 sur une cellule tenue à part) avec le reste figé, comparé à la référence.
4. **Invariance** : renommage des jetons, permutation de l'ordre d'apprentissage (mélange/curriculum).
5. **Séparation** : l'information sur l'opération est lisible (sonde linéaire) dans un sous-espace sans l'être sur la relation, et la sonde entraînée sur des relations vues se transfère aux relations tenues à part.
6. Aucun vecteur intermédiaire n'est appelé « concept » sans satisfaire 1–5 contre un contrôle de même capacité.

## 4. Règles de décision
Une brique n'est retenue que si elle améliore COMP et CF_COMP (pas seulement IID) de façon séparée de ses contrôles (min des graines de la brique − max du contrôle ≥ 0,05) et satisfait 2 et 3 ; sinon elle est close avec bilan, sans série d'ajustements.
