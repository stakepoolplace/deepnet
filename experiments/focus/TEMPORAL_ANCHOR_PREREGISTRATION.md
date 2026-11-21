# Pré-enregistrement — épisodes temporels supervisés (bras DXT) : manque d'ancrage temporel ou limite d'architecture ?

Rédigé le 2026-11-21 AVANT l'entraînement. Suite de TEMPORAL_COLLAPSE_ANALYSIS.md (1 modèle sur 10 par bras effondré en TEMP_NATIVE sur une décision structurelle précise, parfait en PHYS).
**Statut : test de cause, exploratoire. Ce n'est PLUS un transfert zéro-coup physique → temporel** : le bras voit du raisonnement temporel supervisé. Il ne remplace aucun critère historique et ne s'ajoute pas au protocole de transfert strict.

## Hypothèse H-T
Les effondrements temporels viennent d'un manque d'ancrage : le raisonnement n'est jamais supervisé en domaine temporel (seulement une exposition de composition sans étiquette de raisonnement). Quelques épisodes temporels supervisés suffisent à fiabiliser la lecture structurelle en TEMP.
## Bras
**DXT** = DX (corpus de D, exemption des jetons objectif/prédicat de l'anonymisation, mêmes 24 époques, 1500 sessions par époque, dernier instantané, graines 1–10) où 100 des 1000 sessions d'origine sont REMPLACÉES par 100 sessions temporelles supervisées (900 d'origine, 500 structurelles, 100 temporelles : budget identique). Les sessions temporelles : épisodes de chaîne temporelle de CestGenerator.implicitTemp (surface d'entraînement, mots natifs BEFORE_BY / AFTER_BY, longueurs 1 et 2, sans distracteur ni chaîne concurrente), générés avec une graine propre (40 000 + graine du modèle), disjoints par signature de tous les jeux (historiques, test G, validation, test H) et des doublons. Aucune famille G/H temporelle (chaînes concurrentes, cycles, ruptures) n'est présentée en TEMP à l'entraînement : les évaluations G et H en TEMP_NATIVE restent des familles structurelles inédites dans ce domaine ; seul le jeu « TEMPORAL_NATIVE / S1 » devient proche de la distribution d'entraînement (il ne sert qu'à la non-régression).
## Prédictions fixées d'avance
- **P1** : aucune des 10 graines n'a d'effondrement temporel (arrêt exact moyen G en TEMP_NATIVE ≥ 0,50 pour chaque graine ; DX : 1 graine sur 10 sous 0,50).
- **P2** : taux SS2 ≥ 9/10 (DX : 8/10).
- **P3** : NO_COMPUTE ≥ 0,90 pour les 10 graines (comme DX) et aucune dégradation de la relation en PHYS (score G ≥ 0,99).
Lecture : P1 et P2 tenues → l'effondrement est un manque d'ancrage temporel (réparable par quelques épisodes supervisés) ; P1 non tenue → il reste des effondrements malgré l'ancrage : limite de l'architecture ou de l'optimisation. Un taux 9/10 ne se distingue pas de 8/10 à 10 graines : on conclut surtout sur P1 (nombre d'effondrements) et sur la nature des échecs restants.
## Limites
Exploratoire ; 10 graines ; un seul volume d'ancrage (100 épisodes) ; mélange avec la recette DX (changement d'un facteur à la fois : l'effet de l'exemption est déjà mesuré par DX) ; ne dit rien du transfert zéro-coup.
