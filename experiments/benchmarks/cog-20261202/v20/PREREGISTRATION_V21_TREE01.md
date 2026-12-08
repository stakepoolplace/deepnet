# Préenregistrement V21 — TREE-01 : fermeture fonctionnelle dans les deux emplacements (TREE privilégié)
Rédigé avant exécution. Contexte : revue stratégique validée (P1). TREE devient l'opérateur privilégié ; SHARED reste la référence d'apprentissage séquentiel. Code `Abs03` (`/tmp/icl-rel39` ; options `shape=bal|rand`, `lex`), segmentation et identité des mots de code **fournies** (constituants fournis ; aucune table de S3 dans le modèle).
## Bras et mondes
- Bras : SHARED (repli gauche) ; TREE-bal (réduction équilibrée) ; TREE-rand (parenthésage aléatoire à chaque exemple d'entraînement).
- Paramètres communs : ktr = 4, 1 500 mises à jour, réponse finale seule.
- **Graines d'initialisation 1–3 × mondes indépendants (lexiques) 17, 3, 5** : 27 exécutions.
## Mesures
- Emplacements (A ∘ B, A et B réduits par le modèle) : u×u, c2×u, u×c2, c2×c2, c3×u, u×c3, c3×c3, c4×c4 (profondeur jamais vue).
- Parenthésages aléatoires K = 4, 6, 8.
- K = 1–8 sous la forme de l'architecture.
- Interchangeabilité dans les deux emplacements : même produit → même prédiction ; produit différent → prédiction change (contrôle anti-effondrement).
## Contrastes principaux (2), unité d'analyse = (graine, monde), 9 paires
- **T1** : TREE-rand vs TREE-bal sur le minimum, par exécution, de {u×c3, c3×u, c3×c3, c4×c4, parenthésage aléatoire K6, K8}.
- **T2** : TREE (le meilleur de T1, sinon TREE-bal) vs SHARED sur u×c2 et u×c3 (emplacement d'unité).
- Règle : différence moyenne ≥ 0,10 et ≥ 8/9 paires dans le même sens.
## Critère de « fermeture fonctionnelle »
Pour un bras, dans ≥ 8/9 exécutions :
- tous les emplacements ≥ 0,90 ;
- parenthésages aléatoires K6 ≥ 0,90 ;
- interchangeabilité ≥ 0,95 avec contrôle anti-effondrement ≥ 0,90.
## Interprétation préfixée
Le succès établit une **représentation clos de transformations sur constituants fournis** dans un groupe fini à 6 éléments. Il n'établit ni l'acquisition d'une abstraction fonctionnelle nouvelle, ni la découverte des constituants. Un automate fini à 6 états suffit à cette tâche ; la référence « automate » correspond à SHARED.
