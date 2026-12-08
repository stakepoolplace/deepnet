# Audit de la représentation des compétences (DEV-01, code gelé `dev_run.py` / `dev_agent.py`)

| Aspect | Représentation actuelle | Constat |
|---|---|---|
| Effet recherché | type d'événement (`grip`, `lit`, `open`) du premier événement déclencheur | un événement parmi plusieurs possibles ; pas de signature d'effet complète (formes, état avant/après) |
| Arguments | emplacements = formes distinctes apparaissant dans le chemin (ordre de première apparition) | un emplacement par forme distincte, **y compris les formes d'actions incidentelles** (chemin de repli `hist[-4:]`) → emplacements superflus (2–3 pour la saisie dans certaines graines) ; aucune distinction entre argument fonctionnel et accident de trajectoire |
| Domaine vérifié | `classes[i]` = formes ayant réussi (union, jamais réduite) | un seul domaine par emplacement ; pas de statut « supposé / testé / réfuté » (ajouté en DEV-01′ : `refuted`, profil) |
| Politique | séquence d'étapes (primitive G, REACH(slot), sous-compétence(slots)) ; REACH = table Q en boucle fermée ; le reste est une **séquence fixe** de sous-options | boucle fermée seulement à l'intérieur de REACH ; pas d'adaptation des étapes intermédiaires |
| Terminaison | fin du programme ; succès = événement du type attendu (test défectueux, voir erratum) | |
| Dépendances | sous-compétences appelées par nom ; héritage de domaine par emplacement (`insts`) | |
| Coût | non enregistré par compétence | lacune |
| Fiabilité | 4/5 essais lors de la vérification, non conservée ensuite | lacune : pas de taux de succès mis à jour |
| Généralisation | formes nouvelles autorisées si le domaine ne contient aucune forme présente ; pas de test de similarité | assimilation = « tout est permis » ou « domaine strict » |
| Observations justificatives | chemin du graphe + 5 essais | non conservées |
Particularités : (1) compilation unique par type d'événement ; (2) initiation = main libre (appris par construction des gabarits) ; (3) `ev_shapes`, `world_shapes` sont des restes de conception.
