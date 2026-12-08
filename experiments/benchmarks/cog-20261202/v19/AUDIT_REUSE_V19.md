# Audit des composants réutilisables (v12–v18) pour V19

| Composant | Où | Réutilisable pour V19 ? | Remarque |
|---|---|---|---|
| Perception (composantes connexes, attributs col/shp/w/h/n/x/y, `world18.perceive`) | `v17/lang/world.py`, `v18/world18.py` | Oui pour les environnements cogd ; DEV-01 utilise un monde synthétique à observations déjà objectifiées | La perception pixel est hors périmètre de DEV-01 ; défaut de coupe (v17) corrigé en v18 |
| Représentation d'objets (entités à attributs, clés d'identité P2) | `v18/rekey.py` | Oui (entités + attributs) | Clés sans collision (leçon C4) |
| Mémoire des observations / événements | `Dataset`, `c2lib.collect` | Oui (journal d'événements) | Étiquette poolée (leçon C3) à éviter : DEV-01 décompose par signature d'événement |
| Graphe des transitions observées | `cogd` agent Java v14–v16 ; C5b spécifié non lancé | Oui (concept) ; DEV-01 le réimplémente à l'échelle abstraite | |
| Modèles des effets d'actions | v12–v16 (schémas) | Partiellement | Relations apprises peu fiables (v15) ; ici effets = signatures d'événements |
| Planificateur | agent Java (X-oracle ≈ 11 actions/niveau) | Oui comme concept ; DEV-01 : recherche dans le graphe abstrait | Efficace si relations exactes |
| Mémoire des échecs | v16 | Oui (comptes par (état, action)) | |
| Généralisation (abstraction d'identités, `eq` L1) | `lang.py` | Plus tard (DEV-09) | |
| Moteur d'induction relationnelle (L1, MDL, VS) | `lang.py`, `hyp5/6/7`, `vs.py` | **Non utilisé comme point de départ** ; réservé à l'abstraction ultérieure des compétences | Bilan v12–v18 : goulot = étiquette poolée, évidence faible, pas de signal d'insuffisance |
Aucun composant supprimé. Code V19 dans `v19/` (nouveau répertoire, sans branche git : aucune action git).
