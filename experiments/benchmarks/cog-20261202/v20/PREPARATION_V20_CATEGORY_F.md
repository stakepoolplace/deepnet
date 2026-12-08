# Préparation de la catégorie F (composition de deux mécanismes) — instruments à valider, rien d'exécuté

**Capacité distincte de D** : D = intégrer plusieurs expériences pour identifier UN mécanisme ; F = combiner deux mécanismes identifiés séparément pour produire un effet qu'aucune démonstration n'a produit. La réussite en D n'implique pas la réussite en F (et inversement).

## Monde proposé (RelWorld-2, extension de `Rel`)
Deux mécanismes à propriétés cachées P1 (activation) et P2 (libération), P1 ≠ P2, tirés par instance : (A) interaction (x, y) avec x.P1 = y.P1 ⇒ y devient ACTIVÉ (jeton d'état visible) ; (B) interaction (x, y) avec x.P2 = y.P2 ET y activé ⇒ effet cible (anonyme) ; B sur un objet non activé : aucun effet. Objectif : produire l'effet cible. **Séquence recherchée** : A(a, b) puis B(b, c), les deux paires de requête étant distinctes (b partagé).
**Démonstrations (contexte)** : expériences A seules (objet activé visible), expériences B seules **sur un objet déjà activé au départ** (état initial du contexte), échecs de B sans activation ; **aucune démonstration ne contient la séquence A puis B**. Chaque mécanisme est identifiable séparément (D appliqué deux fois) ; la composition est donc nécessaire.
**Ordres différents** : variantes où l'objectif exige B' puis A' (rôles P1/P2 permutés par instance) et variantes où les paires de requête sont ordonnées différemment ; valeurs inédites, leurres de type V19 (objet connu à fonction changée).
## Vérifications avant exécution (instruments)
(i) énumération d'hypothèses (P1, P2) cohérente avec le contexte = 1 ; chaque demi-contexte laisse ≥ 2 ; (ii) l'unique plan optimal de la requête est de longueur 2 et distinct de tout plan démontré (aucune séquence copiable) ; (iii) références : copie de la dernière réussite, adaptation, association, une seule expérience, exhaustive bornée (oracle), expert ; aucune ne doit atteindre l'oracle sans intégration ; (iv) équilibre des paires (P1, P2), des ordres et des positions ; absence de fuite par la dernière expérience / fréquences ; (v) faisabilité : succès de l'oracle 1,0.
## Critères proposés (non gelés)
Succès de composition ≥ meilleure référence de copie + 0,25, borne basse > 0 ; sensibilité aux conséquences (masquage) ; ordre inversé ; non-régression sur D ; généralisation aux valeurs inédites. Une réussite en D ne sera pas présentée comme une composition.
