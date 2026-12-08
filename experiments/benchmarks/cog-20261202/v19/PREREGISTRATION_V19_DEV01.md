# Préenregistrement V19 — DEV-01 (découverte, reproduction volontaire, réutilisation de compétences)

Gelé avant exécution sur les graines **101–124** (24 mondes indépendants : formes, couleurs, positions tirées par graine). Pilotage (graines 1–8, 8 itérations de correction d'instrument : attribution causale par relâchement, initiation main libre, héritage des domaines, dédoublonnage par type d'événement, début de situation canonique, correction du critère `caused`, sondes sans repli aléatoire sur domaines inconnus) : diagnostique. Étude : `STUDY_V19.md` ; audit : `AUDIT_REUSE_V19.md` ; architecture et prédispositions : `ARCHITECTURE_V19.md` ; instruments validés par `test_dev.py` (`test-dev-output.txt`).

## Question
Un agent doté d'actions élémentaires peut-il (1) découvrir sans but fourni quels effets il peut produire, (2) apprendre à les reproduire volontairement sous forme de compétences réutilisables, (3) réutiliser ces compétences pour acquérir plus vite un effet dans un monde aux entités inédites ? **H-arch non démontrée** : seul un fonctionnement élémentaire est testé.

## Protocole
W1 (développement, 8 000 interactions) : 3 blocs, 2 plots, lampe (spontanée, p = 0,06), horloge (couleur toutes les 5 pas), vent (p = 0,03). Aucun but. W2 (transfert, 12 000 interactions) : formes **nouvelles**, 3 plots, portail (s'ouvre avec ≥ 2 plots allumés). Situations (positions, couleurs) tirées à chaque épisode. Budgets d'interaction égaux ; toutes les interactions d'essai, de vérification et d'exploration sont comptées ; les sondes (20 situations fraîches, 60 pas, sans apprentissage) ne le sont pas.
Agents : **A** exploratoire aléatoire (+ répétition) ; **B** A + mémoire de séquences d'actions menant à un événement, rejouées en boucle ouverte (mémoire épisodique sans abstraction) ; **C** agent à compétences (REACH appris, composition, exploration par graphe avec priorité aux nœuds avancés) ; **D** C avec sélection par progrès d'apprentissage ; **P** compétences prédéfinies avec leurs domaines (plafond expérimental, privilégié) ; contrôles issus de la même fin de W1 de C : **Cnolib** (bibliothèque et REACH supprimés), **Crand** (même nombre de macros aléatoires, REACH supprimé).
But d'évaluation W1 : un plot allumé ; W2 : un plot allumé (**principal**, but réutilisé sur formes inédites) et portail ouvert (exploratoire : composition à deux niveaux). Maîtrise = sonde ≥ 0,7 ; coût = premier point de contrôle (tous les 500 pas en W2) atteignant la maîtrise, censuré à 12 000.

## Hypothèses et seuils (graines 101–124)
- **Validité** : P maîtrise le but W2 dans ≥ 0,90 des graines (sinon DEV-01 est non évaluable).
- **H1 (DEV-01a)** : à la fin de W1, la classification contrôlable/spontané de C a un rappel ≥ 0,75 et ≤ 0,20 de faux contrôlables sur les événements spontanés (lampe, horloge) ; A, B rapportés.
- **H2 (DEV-01b)** : C acquiert REACH et une compétence de saisie vérifiée dans ≥ 0,75 des graines et sa sonde « allumer un plot » en fin de W1 est ≥ 0,5 en moyenne ; A, B ≤ 0,20.
- **H3 (DEV-01c)** : en W2, C − Cnolib ≥ +0,20 sur la fraction de graines maîtrisant (IC95 % > 0) et coût médian C ≤ 0,6 × Cnolib ; idem C − Crand ; C − B ≥ +0,30 (IC > 0).
- Exploratoire sans seuil : D − C ; but « ouvrir le portail » ; coûts de calcul.
- **Arrêt** : si H2 échoue, la boucle compétence n'est pas établie ; si H3 échoue malgré H2, « la réutilisation n'accélère pas l'acquisition dans cette implémentation ». Aucun seuil modifié a posteriori. Unité : graine ; IC95 % bootstrap 10 000 ; échantillon : n = 24, seuls des effets ≥ 0,2 sont interprétés.
- Interprétation : la maîtrise d'une compétence ne démontre aucun concept ; la réutilisation n'est attribuée aux compétences que si Cnolib, Crand et B ne l'expliquent pas (mémoire, nombre d'options, nombre d'expériences).
