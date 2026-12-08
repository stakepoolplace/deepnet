# Proposition d'expérience métacognitive (non préenregistrée, non exécutée, séparée de v15) — 2 décembre 2026
À préenregistrer après le rapport v15 ; ne dépend pas de ses résultats sauf pour le choix du point d'insertion.

## Mécanisme général à tester (« boucle prédiction → action → observation → attribution → révision → décision »)
Chaque décision guidée par un concept enregistre : le concept, sa **liaison** (objets instanciés), le **contexte** (traits observables courants) et les **prémisses** de la prédiction (pour « A puis B ouvre B » : (1) A change quand on le clique ; (2) B change après A). Après action, on compare chaque prémisse à l'observation :
1. prémisse 1 fausse → erreur d'**ancrage** (l'objet choisi n'est pas du rôle supposé) : le contre-exemple est ajouté **à l'objet / à ses attributs** (spécialisation du motif A par exclusion), la confiance du concept n'est pas touchée ;
2. prémisse 1 vraie, prémisse 2 fausse → erreur de **relation ou de contexte** : on cherche, parmi les traits observables qui diffèrent entre cet échec et les succès du même concept, un trait discriminant (comparaison générique de deux ensembles d'observations, sans prédicat de jeu) et on l'ajoute comme condition d'application ; sinon la confiance du concept baisse ;
3. dans tous les cas la comptabilité d'un concept ne compte une confirmation que si son antécédent a été **observé vrai** (fin de la confirmation par vacuité) ;
4. la prochaine décision recalcule ses candidats avec les connaissances révisées (aucune interdiction ad hoc de répéter une action : un plan n'est répété que si la révision laisse le concept applicable dans le contexte courant).
Pas de liste noire spécifique à Key, ni d'interdiction « une paire une seule fois » ; les traits de contexte sont les attributs perceptifs et l'historique d'effets déjà disponibles, pas des états du générateur.

## Conditions (mêmes 16 environnements Key de cogd, graines 1–5, 2 000 actions ; ou les environnements de v15)
S0 = X00 de v15 (aucune révision). S1 = X00 + boucle complète (1–4). S2 = X00 + seule la règle 3 (comptabilité sans vacuité). S3 = X00 + interdiction arbitraire de répéter une paire échouée entre vies (contrôle : vérifier que l'effet de S1 ne se réduit pas à cette interdiction). Option de transfert : mêmes conditions sur une famille de développement différente (SWITCH, ARM) pour vérifier que le mécanisme n'est pas propre à Key.
## Mesures et hypothèses candidates (à fixer avant exécution)
Coût censuré par niveau ; taux de résolution ; réussite effective des plans ; taux de plans refaits après échec ; part de vies perdues ; précision des schémas **utilisés** (pas globale) ; confiance d'un concept avant/après un échec ; temps de calcul. H1 : S1 ≤ 0,70 × S0 et taux de répétition après échec ≤ 25 % ; H2 : S1 ≤ 0,85 × S3 (l'effet n'est pas seulement l'interdiction) ; H3 : S2 seul réduit déjà le taux de plans à antécédent faux ; H4 : transfert hors Key sans réglage ≥ 0,85 × l'effet sur Key. Critères d'invalidité : régression de comportement quand les règles sont désactivées ; fuite de relations exactes.
## Risques
L'attribution des échecs peut être biaisée par la même confusion « tout changement = réponse » : le critère de réponse doit être restreint à l'objet cliqué (changement local de son voisinage) comme mesure, sans coder les effets du générateur. Sans cela, la prémisse 1 n'est pas observable.
