# V20 — Note d'architecture : attention hiérarchique, contextuelle et récursive

Note architecturale, pas un protocole. Aucune implémentation conjointe de C, D, E, F n'est proposée. Les résultats V20 (R-B, F3, latent) n'infirment ni ne valident ce programme : R-B ne teste que B, de façon très partielle.

## 1. Les six mécanismes
| | Dans un Transformer classique | Ce que la proposition ajouterait réellement | Test minimal de nécessité |
|---|---|---|---|
| **A** Attention sur les tokens | Existe : projections Q/K/V sur des positions ; les têtes peuvent former des motifs de groupement implicites (induction, « previous-token heads ») | Rien : c'est la référence | Base plate, positions absolues et relatives |
| **B** Agrégation apprise des propriétés par objet | Possible implicitement (une couche peut agréger les trois tokens d'un objet dans la position du dernier token) ; non adressable comme unité | Une unité explicite par objet, construite par une fonction apprise sur des membres désignés (R-B : MLP sur les 3 tokens précédents, regroupement fourni par la structure de la séquence, donc prédisposition) | pad (même longueur), objRand (mauvais regroupement), plate à positions relatives |
| **C** Représentations relationnelles adressables | Les paires s'expriment implicitement dans les têtes (score Q·K) ; les valeurs relationnelles ne sont pas des unités stockées/recherchables | Des unités r(x,y,P) produites par une opération (p. ex. attention croisée objet×objet), conservées avec une clé, retrouvables par contenu par d'autres opérations | O1/O3 : fournir des correspondances/drapeaux de relation rend polarité et sélection triviales (1,00) → c'est ce que C devrait fabriquer sans qu'on le donne |
| **D** Attention contextuelle sur des groupes | L'attention s'applique à des tokens ; les groupes existent seulement si une couche les écrit dans des positions | Un deuxième niveau d'attention dont les clés/valeurs sont des unités B/C (au lieu de tokens), avec contexte (tâche, mécanisme) comme requête | Comparer attention sur unités vs sur tokens à calcul égal |
| **E** Construction récursive d'unités | Profondeur = composition de transformations, mais sans unités nommées ni réutilisation d'une même opération à plusieurs niveaux | Une opération appliquée à ses propres sorties (poids partagés entre niveaux, ou boucle sur la mémoire d'unités) : r(r(x,y),z) | Composition : instrument de `PROPOSAL_V20_COMPOSITION.md` (L4) ; coût marginal de profondeur |
| **F** Influence descendante | Résidu/attention causale ne laisse pas un niveau haut modifier un niveau bas dans la même passe (sauf second passage ou itération) | Les représentations supérieures biaisent la lecture des niveaux bas (re-lecture d'objets selon le mécanisme/masque ; cf. mask-selection) | Deux passes (bas→haut→bas) vs une passe de profondeur double (contrôle de calcul) ; pilote latent T3/T4 déjà sans bénéfice dans le cas F3 |

## 2. Ce que les données V20 permettent de dire
- Goulot localisé (R1 composé : comparaison + polarité + sélection de masque ; puis adressage par contenu de l'action) : compatible avec un besoin de C (unités relationnelles), pas démontré.
- B seul (R-B) : aucun gain sur la disposition (voir REPORT_V20_LAYOUT_F3.md pour le test de distance) ; ne dit rien de C–F.
- Latent (reinjection d'états) sans bénéfice sur F3 ; non concluant sur F ni E.

## 3. Une représentation intermédiaire n'est pas un concept
Une unité vectorielle ne devient un « concept » que si elle remplit des critères mesurables, à documenter avant toute interprétation :
1. **Réutilisabilité** : la même unité est consommée par ≥ 2 opérations aval ; une sonde linéaire/un lecteur entraîné sur une opération se transfère à une autre au-delà du hasard ; gel de l'unité → coût d'adaptation d'une nouvelle opération plus faible que sans unité (mêmes exemples).
2. **Généralisation** : invariance au renommage des valeurs, à la disposition (distance, ordre, permutation), à de nouvelles valeurs ; contrôle objRand/pad/capacité égale.
3. **Composition** : cellules relation × opération tenues à part (L1–L4 de la proposition de composition) ; chaîne r(r(x,y),z).
4. **Causalité** : échange d'unités entre contextes (activation patching) → la réponse change comme prévu ; ablation → dégradation ciblée.
5. **Adressabilité** : une requête distincte retrouve l'unité par contenu (précision/rappel) à distance et nombre de distracteurs variés.
6. **Non-prédisposition** : consigner explicitement ce qui est fourni par la structure (groupement, slots) pour ne pas parler de « découverte autonome ».
Tout résultat doit être comparé à un contrôle de même capacité/longueur sans la propriété testée.

## 4. Ordre de travail recommandé (hypothèses indépendantes)
1. Composition d'opérations (instrument sans architecture à objets) : établir si une plate apprend la composition ; si oui le programme C–F n'a pas ce motif à expliquer.
2. Hypothèse neuve H-C (pas une modification de R-B) : unités de relation r(x,y,P) construites par attention croisée, adressées par une opération de sélection ; à tester sur O3 (15 drapeaux fournis → décision 0,23 est l'écart à combler) avec contrôles pad/rand.
3. D, E, F seulement après un signal de C, un par un.
