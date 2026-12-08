# Préenregistrement V21 — ACQNET-REP : réplication d'AcqNet (initialisations × mondes indépendants), extension réelle et coûts complets
Rédigé avant exécution (essai technique à 150 maj., init 99, monde 5, hors analyse). Rapport technique antérieur : `REPORT_V21_ACQNET_TECH.md` (1 graine).
## Plan
- Code `AcqNet rep <init> <monde> <upd> <retenus>`, classes `/tmp/icl-rel40`.
- Opérateur TREE entraîné sur parenthésages aléatoires (8 000 maj., mots de longueur ≤ 6). Constituants (générateurs) **fournis**.
- Mondes : 0 (transpositions adjacentes), 11, 22 (3 générateurs tirés au hasard qui engendrent S4).
- Graines d'initialisation 1–3, **distinctes** de la graine de monde.
- `retenus` ∈ {0, 4} :
  - avec 4, quatre éléments de S4 ne sont **jamais produits** pendant l'entraînement de l'opérateur ;
  - trois des six macros de niveau 1 désignent alors un élément retenu, ce qui correspond à une extension réelle de l'espace des transformations connues du modèle ;
  - les cibles et les issues de validation restent observables (∉ retenus).
- 18 exécutions.
## Conditions de mémoire
| Condition | Contenu conservé |
|---|---|
| S | **référence symbolique compacte** : l'élément complet, 1 entier ; composition par table (non neuronale, borne supérieure) |
| T | recalcul depuis la définition |
| R | résultats contexte → issue |
| M | vecteur compilé depuis la définition |
| P | embedding appris depuis les issues seules |

Validation : 20 requêtes sur des contextes nouveaux, seuil 0,9. Niveau 2 : 3 macros définies sur des macros.
## Catégories distinguées
- (a) Transformation nouvelle par rapport aux générateurs : toute macro, car l'élément n'est pas un générateur.
- (b) Déjà présente dans l'espace fonctionnel appris : macros d'éléments connus.
- (c) Nouvelle abstraction réutilisée cumulativement : niveau 2.
- (d) Extension réelle des connaissances disponibles : macros d'éléments retenus.
- S4 reste un instrument de diagnostic fini. Aucune de ces catégories n'est une acquisition conceptuelle ouverte.
## Critères (unité = exécution)
- **E1, réplication du cycle.** M valide ≥ 4/6 macros de niveau 1 et réutilise à 2 unités ≥ 0,85, dans ≥ 7/9 exécutions (par valeur de `retenus`).
- **E2, extension réelle** (`retenus` = 4). Macros d'éléments retenus validées par M ≥ 2/3, et réutilisation de ces macros ≥ 0,80, dans ≥ 6/9 exécutions. Sinon, l'extension n'est pas démontrée.
- **E3, coûts.** Pour M contre T, calcul du nombre d'usages d'amortissement n* = (A_M − A_T) / (c_T − c_M), avec A le coût d'acquisition en compositions et c les compositions par usage ; si A_M < A_T, l'amortissement est immédiat. Stockage et consultations rapportés. Comparaison descriptive à S.
- **E4.** P (compétence apprise depuis les issues) comparé à M sur la réutilisation à 2 unités, de façon descriptive.
