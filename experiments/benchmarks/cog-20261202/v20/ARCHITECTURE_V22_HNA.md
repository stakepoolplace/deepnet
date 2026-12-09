# HNA V22 · Architecture du premier prototype

Le prototype fait évoluer plusieurs groupes neuronaux suivant le même calcul. Chaque groupe reçoit la même séquence de jetons et dispose d'un plongement de groupe appris. Pour une position p au tour t, le groupe i calcule une proposition (q_i^t(p)) par auto-attention causale REL, avec normalisation et résidu. Les messages se forment à partir des propositions du même tour à la même position. Le MLP du groupe lit sa proposition et le message puis ajoute sa sortie en résidu. La tête finale lit la moyenne des états des groupes au dernier jeton.

Dans N3, le message est la moyenne des propositions, groupe émetteur compris. Dans N4, une porte MLP reçoit la concaténation des propositions émettrice et réceptrice. Un softmax sur les émetteurs donne les poids du message. La non-linéarité de la porte permet au classement des émetteurs de dépendre du récepteur. Une simple couche affine suivie d'un softmax aurait annulé la contribution additive propre au récepteur. Chaque tour réutilise les mêmes poids. N3S partage aussi les poids entre groupes. N2 utilise un seul groupe sur deux tours. Les deux tours de traitement restent sur le même axe de jetons.

L'interface d'intervention de Hna accepte le remplacement d'une production à une position et à un tour précis. Le donneur conserve la dimension du receveur. Le remplacement intervient avant les échanges et influe sur les groupes consommateurs dès le même tour. La neutralisation est un remplacement par zéro. Ces mécanismes permettent de préparer N5, où la réutilisation devra être mesurée hors contexte et sur d'autres arguments.

| Mécanisme | État au relais |
|---|---|
| Groupes de même calcul, poids indépendants ou partagés | Implémenté et testé |
| Échanges fixes et pondérations apprises | Implémenté et gradients vérifiés |
| Causalité sur les jetons et tours récurrents | Vérifiée sur les fixtures T0 |
| Transplantation et neutralisation de productions | Vérifiées techniquement |
| Réutilisation fonctionnelle acquise | À mesurer sur un producteur maîtrisé |
| Niveaux qui construisent des unités propres et échanges ascendants/descendants | Proposition à instrumenter |
| Spécialisation, mobilisation utile et coopération | Hypothèses à éprouver |

Pour ajouter un niveau d'abstraction, la prochaine interface devra déclarer comment les productions du niveau inférieur deviennent des unités, à quels instants elles deviennent accessibles et quels objectifs les font évoluer. Une pile supplémentaire sur les mêmes jetons représente une profondeur de calcul.

## Interface récurrente optionnelle

L'option `fr.rcrn.icl.HnaStateScan` fait de chaque mot un appel causal de N3 dont l'entrée est l'argument courant suivi du segment. Les paramètres des groupes, messages et heads historiques sont conservés. Le pool final du dernier jeton (h_i) produit (z_i=\mathrm{Linear}(\mathrm{LayerNorm}(h_i))), une ligne à douze classes. Le scan historique transmet (h_i). `HARD_STATE` sélectionne le maximum parmi les six logits d'état. `SOFT_STATE` transmet `softmax(z[0:6]) @ tokens.E[16:22]`. La dernière décision demeure sur les douze classes. Le chemin doux met à jour les plongements d'arguments et transmet la perte suivante au producteur. Les gradients du mode dur ne traversent pas la sélection de classe.

En condition lettres, l'interface reçoit les jetons d'état initial et les coupures de la chaîne. Les cibles des conséquences supervisent l'entraînement. Le chemin autonome reçoit un type d'observation sans champ pour ces cibles. Le code de l'oracle d'argument est séparé. Le mode lexical historique garde le contrôle privilégié par identité. `HnaReinject` permet également une matrice d'alignement et un objectif qui évalue un autre consommateur sur la même production, avec témoin apparié. L'interface E1 transmet des lignes pour trois facteurs binaires et réutilise le même bloc HNA. Le noyau `Hna` et les anciens lanceurs conservent leurs points d'entrée.

Les groupes restent homogènes dans leur calcul. Les sondes de greffe mesurent les réponses de chaque lecteur après l'échange interne et les distinguent de la substitution d'une coordonnée d'argument. La fermeture d'une représentation d'état et la composition d'une transformation réutilisable sur un nouvel argument constituent des hypothèses distinctes. [Pilote HNA-REINJECT-01](PREREGISTRATION_V22_HNA_REINJECT_01.md) · [Préparation du conjoint et du transfert](PREPARATION_V22_HNA_JOINT_TRANSFERT.md)

## Interface de transformation et de propriétés

`HnaFunctionPilot` utilise le même bloc pour le constructeur qui prend deux codes de fonctions et pour le consommateur qui prend un code et un nouvel argument. Le code détaché reste exploitable après remise à zéro du ruban. Le premier pilote ne franchit pas la porte fonctionnelle malgré la maîtrise élémentaire. `HnaFactorSelector` propose un appel partagé par propriété avec un contrôle dense et une variante de sélection apprise qui agrège les entrées avant l'appel. La sélection est vérifiée par différences finies. Elle ne pose aucune correspondance entre numéros de groupes et fonctions cognitives. [Rapport HNA-FUNCTION et E2-DIAG](REPORT_V22_HNA_FUNCTION_E2_DIAG.md)

## Opérateurs et conservation explicite de l'état

`HnaOperatorPilot` fait émettre à N3 un opérateur linéaire par action, soumis aux seules conséquences primitives. `HnaBilinearComposition` ajuste depuis des paires exécutées les coefficients d'une contraction de topologie fournie. Le produit engendre un code d'opérateur réutilisable, indépendant de l'argument. Ces chemins optionnels ont une structure algébrique explicite. `HnaLearnedRoutes` apprend une distribution sur des candidats factorisés avec préférence optionnelle pour les littéraux. `HnaActionFrame` constitue la référence à lecture partagée par objet, et DELTA apprend à conserver chaque champ ou à le remplacer. Les trois adaptations prolongent les pilotes sous leurs hypothèses respectives. [Mesures et limites](REPORT_V22_HNA_REPARATIONS.md)

## Interface commune et suites

`HnaUnifiedCell` prend des slots observables et un contexte. Les mêmes groupes N3 produisent un delta borné et une porte par slot à partir de requêtes d'écriture après les observations. La porte nulle conserve exactement le slot. Les contextes peuvent être liés à une opération puis réutilisés séquentiellement avec les mêmes poids. Le premier banc sépare les apprentissages sur des fixtures et garde le transfert comme test distinct.

`HnaOperatorProgression.Operation` porte une application composable. L'opérateur affine fermé utilise des coordonnées homogènes, tandis que `HnaQuadraticPilot` conserve une organisation d'appels pour éviter la troncature après des cisaillements. `HnaPlanningInstrument` ne dépend que d'un prédicteur et d'un inventaire fourni et sépare recherche et validation de l'effet.

[Rapport de convergence](REPORT_V22_HNA_CONVERGENCE.md) · [Suites](PREPARATION_V22_HNA_CONVERGENCE_NEXT.md)
