# Analyse des erreurs de prédiction de ConceptMemory (v12-b, COG clic, validation) — 2 décembre 2026

Rapport produit par un agent d'analyse (lecture seule) à partir de `diag/out/*.trace` (rejeu de diagnostic, comportement identique aux classes figées : `conceptPredictions`, `Ok` et `actionsUsed` identiques sur 144/144 parties), `val/results.jsonl`, `dev/results.jsonl`, `ConceptMemory.java`, `scripts/cog_gen.py`. Consigné tel quel par l'agent principal. Scripts d'analyse : répertoire temporaire de la session (`ana1/`, non versionné).

## 0. Périmètre
- Traces : 144 rejeux (graines 1–3, environnements 6–8), 548 prédictions dont 139 erreurs (74,6 %). Sur les 5 graines, `val/results.jsonl` : 949 prédictions, 270 erreurs.
- v12-b oublie tout à chaque niveau (`forget()` au changement de niveau) : la catégorie « schéma d'un niveau antérieur dont le mécanisme a changé » (COG-06/13/16) est vide par construction ; le journal n'atteint jamais MAX_LOG (max 406 sur 600) : pas d'éviction. L'attribut `in` vaut 0 partout (inutilisé).
- 52 des 139 erreurs (37 %) sont des reclics de la même cible inerte dans le même niveau (87 cibles distinctes) : erreurs non indépendantes.

## 1. Où sont les erreurs : la famille de mécanismes (validation, 5 graines)
| Famille | justes/prédictions | précision | part des 270 erreurs |
|---|---|---|---|
| EXCH seul | 267/444 | 60 % | 66 % |
| EXCH+KEY+SWITCH (COG-11) | 55/90 | 61 % | 13 % |
| BUDGET+EXCH | 33/45 | 73 % | 4 % |
| ORDER+SWITCH | 125/145 | 86 % | 7 % |
| KEY (01, 08, 13–16) | 135/147 | 92 % | 4 % |
| ORDER | 59/65 | 91 % | 2 % |
| KEY+ORDER | 5/13 | 38 % | 3 % |
Les familles contenant EXCH portent 83 % des erreurs ; COG-04 est EXCH seul en validation (46/87). Mécanisme EXCH (`cog_gen.py`) : le jeton prend la couleur du dernier pad cliqué ; une porte répond ssi la couleur courante du jeton égale la sienne : **l'activation dépend d'un état transitoire**, alors que `predict()` teste « un objet de rôle A a déjà répondu » (historique jamais effacé).

## 2. Taxonomie des 139 erreurs (règles mécaniques exclusives ; comptes = affectations, pas diagnostics indépendants)
| Cat. | Cause | n | % |
|---|---|---|---|
| C1 | enabler périmé : un pad cliqué après A a écrasé le jeton (précision du schéma A.col==B.col : 29 % avec un pad ultérieur, 78 % sans) | 34 | 24 % |
| C2 | même schéma, A dernier pad journalisé, état pourtant faux (reclics de pad ignorés par `observeClick`; hypothèse non vérifiée) | 18 | 13 % |
| C3 | sur-abstraction : variable `*` sur la couleur du pad | 23 | 17 % |
| C4 | attribution causale fausse : paire A.col ≠ B.col jugée fiable, prédit « répond » (`rescore()` compte « ok » les négatifs triviaux ; `propose()` prend tous les objets ayant répondu depuis le clic inerte : 4,5 candidats par paire en EXCH, 8,4 en KEY) | 26 | 19 % |
| C5 | même cause, prédit « inerte » alors que la porte répond | 16 | 12 % |
| C6 | sur-abstraction sur journal minuscule (spécificité ≤ 5, rôle « taille seule ») ; ces schémas restent justes 44/50 hors EXCH | 11 | 8 % |
| C7 | autre : mélange de modules ORDER+SWITCH ou KEY+ORDER | 11 | 8 % |
Autres constats : la précision ne dépend presque pas du support (≤ 2 « ok » : 64 % ; > 10 : 79 %) ; 68 erreurs (49 %) viennent de schémas déjà contredits (`reliable()` tolère 25 % d'échecs) ; 217 des 234 `CDROP` (93 %) sont en EXCH.

## 3. Pourquoi 99,8 % en développement
Sur les 609 prédictions de développement (608 justes), 590 (97 %) sont en KEY+BUDGET (COG-05) ; seules 16 des 96 parties font une prédiction ; le développement ne contient **ni EXCH ni ORDER** (partition des familles) : toute prédiction y porte sur une relation monotone (clé cliquée → porte ouvrable) où « A a répondu » est exact. Hors COG-05 : 35/36 ; en validation, KEY garde 92 % (135/147). L'écart dev/validation vient donc **de la famille** (changement structurel), pas d'une dégradation générale. Le rôle est toujours porté par la taille (COG-15 : 61/61).

## 4. Origine de la sur-généralisation (classement sur 139 erreurs)
1. Activation traitée comme historique alors que c'est un état non monotone (jeton EXCH, reset ORDER) : 52 (37 %).
2. Attribution causale (candidats = tous les objets ayant répondu ; score avec négatifs triviaux) : 42 (30 %).
3. Sur-abstraction : 34 (24 %).
4. Perte de contexte : ≤ 9 (≤ 6 %), 0 par construction en v12-b.
5. Représentation perceptive insuffisante : 0 mesuré (couleur, forme, taille, rotations suffisent) ; limite réelle : le langage ne peut pas exprimer l'**égalité entre attributs** (A.col = B.col), seulement instance ou `*` (alimente C3–C5 : 65 erreurs).
La sur-généralisation n'est donc **pas** la cause principale. Confiance : forte (~85 %) que EXCH explique ≥ 80 % des erreurs ; moyenne (~60 %) pour l'ordre des rangs 1–3 ; faible pour C2 et C7.
Mesures qui trancheraient (non exécutées) : journal complet des clics et de la couleur du jeton ; exclure les négatifs triviaux de `rescore()` et réduire `propose()` au dernier objet répondu ; prédicteur oracle « état du jeton » ; liaison d'égalité dans les schémas ; rejeu de v12-c sur COG-06/13/16.

## 5. Quatre niveaux de généralisation
- **Perceptive** (couleur, forme, taille, position) : oui au niveau instance et pour les rôles de taille ; COG-15 61/61.
- **Structurelle** (même relation, mécanismes différents) : non mesurable en transfert (journal remis à zéro) ; dans un niveau, le même schéma traite KEY, ORDER et EXCH uniformément (COG-11 : 61 %).
- **Contextuelle** (conditions de validité) : non représentée (aucune condition d'état, aucune portée) ; 49 % des erreurs viennent de schémas déjà contredits.
- **Causale** (soutenue par intervention) : insuffisante ; `propose()` ne teste aucun candidat, aucune intervention contrôlée en v12-b ; seul filet : la révision après coup (`CDROP`).
