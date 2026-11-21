# Effondrements temporels du transfert physique → temporel — analyse (exploratoire, post hoc, lecture seule des modèles entraînés)

Modèles étudiés : DX graine 5, F2 graine 3, F1 graine 4 (effondrés en TEMP_NATIVE, parfaits en PHYS) contre DX/F2/F1 graine 1 (sains) et A2 graine 7 (référence historique à S1 bas). Sondes : TemporalCollapseProbe (précision par composante du pas, forçage) et TemporalTokenProbe (anonymisation de jetons temporels AU TEST). Aucun entraînement ; aucun seuil.

## 1. Chaque effondrement touche UNE composante précise, différente d'un modèle à l'autre
| modèle | compétence (continuer/arrêter) | pointeur A (1er opérande) | pointeur B | opération |
|---|---|---|---|---|
| DX s5 | 1,00 | **0,00 sur tous les pas de calcul** (choisit AFTER_BY ×65 ou BEFORE_BY ×35 au lieu du fait de base AT_TIME) | 1,00 | 1,00 |
| F2 s3 | **ADD 0,00 ; SUB 0,79** (arrête trop tôt) | 1,00 | 1,00 | 1,00 |
| F1 s4 | **LOOKUP 0,00** (ne s'arrête jamais) ; ADD, SUB 1,00 | 1,00 | 1,00 | 1,00 |
| A2 s7 (historique) | LOOKUP 0,70 | 1,00 | 1,00 | SUB 0,74 |
| DX s1, F2 s1, F1 s1 (sains) | 1,00 | 1,00 | 1,00 | 1,00 |
Le reste du modèle fonctionne : ce n'est pas un effondrement global mais d'une décision structurelle (quel fait est la base ; faut-il continuer), chaque fois à la même position en TEMP.

## 2. Ce que ce n'est pas : une dépendance à l'identité des jetons temporels
Anonymiser AU TEST (vecteurs aléatoires) l'objectif GOAL_ARRIVAL_TIME, les prédicats AT_TIME / BEFORE_BY / AFTER_BY, les événements et les rôles, séparément ou tous ensemble :
- ne change rien pour les modèles sains (e2e 1,00 dans tous les cas) : leur décision en TEMP ne dépend pas de l'identité de ces jetons mais de la structure (relations, abstractions de l'ontologie) ;
- ne rétablit aucun modèle effondré (DX s5 : 0,00 → 0,01 à 0,12 ; F2 s3 : 0,24 → 0,24 à 0,40 ; F1 s4 : 0,00 partout).
L'hypothèse « le modèle effondré s'appuie sur des embeddings de jetons jamais entraînés au raisonnement » n'est donc PAS soutenue.

## 3. Lecture
Le transfert physique → temporel s'effectue par la structure et les abstractions d'ontologie ; il ne fonctionne pas pour une décision structurelle précise dans environ un modèle sur dix (par bras et par graine), toujours dans le même sens : parfait en PHYS, effondré sur une composante en TEMP. Les décisions fautives sont des décisions de LECTURE STRUCTURELLE (quel fait est la base d'un calcul ; quand arrêter), le type de décision que l'attention depuis l'objectif doit prendre. En PHYS le modèle peut encore s'appuyer sur des indices propres au domaine (jetons, unités, mots REL_*) ; en TEMP, seuls la structure et les abstractions subsistent, et la règle apprise n'est pas toujours la bonne règle structurelle.
## 4. Non établi
Pourquoi telle graine plutôt que telle autre ; si l'ontologie est le chemin porteur du transfert pour tous les modèles (contrôles d'ontologie existants : NATIVE_swapped / NATIVE_dropped, non rejoués ici) ; si un signal d'entraînement TEMP sans étiquette de raisonnement (exposition étendue) ou un entraînement conjoint sur un second domaine fiabiliserait le transfert ; si 4 modèles suffisent pour généraliser (non : c'est une description de cas).
## 5. Suite proposée (pré-enregistrer avant d'entraîner)
(1) Rejouer les contrôles d'ontologie (standard / permutée / sans abstractions) sur les modèles sains et effondrés pour établir quel chemin porte le transfert ; (2) tester, sur 10 graines, un entraînement qui inclut quelques épisodes temporels SUPERVISÉS (second domaine) ; si le taux passe à 10/10, la défaillance est bien un manque d'ancrage temporel et non d'architecture ; (3) à 20 graines pour distinguer 8/10 de 9/10.
