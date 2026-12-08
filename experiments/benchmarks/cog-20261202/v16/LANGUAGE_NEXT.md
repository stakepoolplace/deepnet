# Langage relationnel minimal et compositionnel — suite de l'étude (théorique ; non mélangée à v16) — 2 décembre 2026
Complète `../v14/AUDIT_LANGUAGE_EXPRESSIVITY.md`. v16 corrige le contrôle (attribution, identité fonctionnelle, mémoire) **sans** toucher au langage des schémas : les relations restent « motif A active motif B » sur cinq attributs, ce qui limite les gains possibles (la relation vraie est une égalité d'attribut avec décalage, jamais abstraite).
**Étapes proposées, génériques, chacune testable seule** :
1. *Comparaison générique de propriétés* : primitive `eq_k(X, Y)` pour tout attribut perçu k ; l'index k est induit, jamais nommé « couleur ».
2. *Variables liées* : un schéma `r(X, Y) :- eq_k(X, Y) ∧ avant(X, Y) ∧ répond(Y)` avec X, Y partagés entre antécédent et conséquent (unification), au lieu de `*` anonymes.
3. *Conditions nécessaires découvertes* : pour un schéma qui échoue dans certains contextes, comparaison de deux ensembles d'observations (succès / échecs) pour proposer un trait discriminant, ajouté comme condition (spécialisation) — c'est l'extension naturelle de la règle R5 (ambiguïté) de v16.
4. *Conjonction* : `tous_ouverts(M) :- ∀ Y ∈ M, ouvert(Y)` à partir de comptages d'un même antécédent sur plusieurs cibles (cas du but, 68 % des erreurs de l'oracle v13).
5. *États transitoires vs persistants* : un état = prédicat à portée d'événement (`depuis(E)`, `jusqu'à(E')`), appris comme intervalle entre un événement-source et un événement-reset (main : source = clic d'acteur, reset = clic de porte).
6. *Composition et concepts de concepts* : un concept appris reçoit un nom réutilisable dans les corps de règles suivants (prédicats inventés), la composition étant un effet de l'induction sur un vocabulaire qui s'enrichit.
7. *Analogie structurelle* : unification de corps de règles (forme et arité) pour proposer des hypothèses sur un mécanisme inconnu.
**Critère de séparation** : l'extension du langage se teste par un nouveau préenregistrement avec les mêmes mesures et la même famille de contrôles que v16 ; v16 est la ligne de base du contrôle métacognitif.
