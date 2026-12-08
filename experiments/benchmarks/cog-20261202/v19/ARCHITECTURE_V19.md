# Architecture développementale minimale V19 (proposition) et prédispositions

## Décisions architecturales
1. **Boucle sensorimotrice centrée sur l'effet** (réaction circulaire fonctionnelle) : action → observation → détection d'événements génériques → test de contrôlabilité (la fréquence de l'événement dépend-elle du contexte d'action plus que de son absence ? les spontanés/coïncidences ne passent pas) → tentative de reproduction → vérification en situations indépendantes → maîtrise.
2. **Compétence = option** (Sutton, Precup & Singh 1999) : ensemble d'initiation (ici : main libre, appris par le gabarit vérifié), politique en boucle fermée (REACH appris par Q-learning sur le déplacement relatif ; compétences composées = séquences paramétrées d'options/primitives), terminaison = événement observable, domaine = formes (classes) ayant réussi, statistiques de maîtrise (essais/succès), coût mesuré en interactions. Une compétence n'est acquise qu'après ≥ 5 essais indépendants (≥ 80 %) depuis des situations fraîches.
3. **Composition** : tout chemin du graphe abstrait ayant produit un nouvel effet contrôlable devient candidat (gabarit paramétré par emplacements de formes), puis compétence si vérifié ; les compétences vérifiées s'ajoutent aux macro-actions disponibles. Héritage des domaines d'emplacements depuis les sous-compétences. Distinction : concaténation (séquence brute rejouée en boucle ouverte = agent B) ≠ composition de politiques réutilisables (agents C/D).
4. **Exploration** : graphe abstrait σ = (saisie, formes sous la main, plots allumés par l'agent, ouvertures) ; exploration par comptes avec priorité aux nœuds les plus « avancés » (progression = saisie + 2·allumés + 4·ouvertures) ; variante D : sélection par progrès d'apprentissage (erreur de prédiction du prochain nœud, moitié ancienne contre récente).
5. **Moteur symbolique relationnel (v17–v18) non utilisé** ici ; réservé à l'abstraction ultérieure.

## Prédispositions fournies par le développeur (documentées)
| # | Prédisposition | Justification / remarque |
|---|---|---|
| P1 | 5 actions élémentaires (4 déplacements, saisir/lâcher) | répertoire sensorimoteur |
| P2 | Perception objectifiée : entités (forme, couleur, position, lit, ouvert), main (position, saisie) | pas de pixels ; formes = classes visuelles ; **aucun genre fonctionnel** n'est donné |
| P3 | Détecteur générique d'événements : changement de position/couleur/état d'une entité, contact main-entité, début de saisie | pas d'étiquette causale |
| P4 | Contextes d'action pour la contrôlabilité : (action), (action, saisie), (action, saisie, contact) | « proprioception » ; fixe l'espace d'hypothèses causales |
| P5 | Représentation relative à soi : signe du déplacement main→entité (x,y) | analogue d'une atteinte égocentrée ; sans cette abstraction REACH n'est pas apprenable en peu d'essais |
| P6 | Attribution d'un allumage à l'agent si l'entité est sous la main lors d'un **relâchement** | critère de contact minimal contre les coïncidences (lampe) ; sans lui des événements spontanés polluent les compétences (constaté en pilotage) |
| P7 | REACH(forme) cible l'entité de la forme la moins « activée » puis la plus proche | biais documenté « préférence pour les entités inchangées » (nécessaire pour répéter un effet sur de nouvelles entités) |
| P8 | Critère de maîtrise : ≥ 4/5 essais depuis des situations fraîches ; REACH : ≥ 85 % sur 20 essais | seuil préenregistré |
| P9 | Début de situation : main au repos en (0,0), sans entité | état initial canonique pour le graphe |
| P10 | Épisodes de 80 pas, remise à zéro de la situation (positions/couleurs) | situations indépendantes |
Non fournis : règles de mécanisme, catégories bloc/plot/lampe/portail, compétences, but, hiérarchie, LLM.
