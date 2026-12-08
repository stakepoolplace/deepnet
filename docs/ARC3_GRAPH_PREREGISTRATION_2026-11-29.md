# Préenregistrement — carte cognitive et exploration de frontière pour ARC-AGI-3 (29 novembre 2026, v2)

Rédigé avant toute partie jouée avec le nouveau mécanisme. Les résultats seront publiés même si les hypothèses sont réfutées.
Suite de `docs/ARC3_PREREGISTRATION_2026-11-29.md` (v1 : hypothèses A1–A3 réfutées, agent complet 2,33 niveaux contre 4,67 pour l'aléatoire).

## Mécanisme (repris de la littérature, non réglé sur les jeux)

Source principale : Rudakov, Shock & Cowley, *Graph-Based Exploration for ARC-AGI-3 Interactive Reasoning Tasks*,
arXiv:2512.24156 (3e du classement privé de l'ARC-AGI-3 Preview, sans apprentissage). Paramètres repris tels quels du code publié :
segments 4-connexes **fond compris**, bande de bord de 3 cellules, rapport d'allongement ≥ 5, ≥ 3 jumeaux, taille moyenne 2–32,
couleurs saillantes = couleurs chromatiques 6–15 de la palette ARC, 5 groupes de priorité.

Correspondances neurobiologiques (interprétation, pas une preuve) :
- **Carte cognitive hippocampique** (Tolman ; Behrens et al. 2018) : graphe orienté des états vus et des transitions observées.
- **Exploration dirigée vers la frontière** (planification par trajectoires internes vers l'inexploré ; Go-Explore, Ecoffet et al. 2021) :
  si l'état courant n'a plus d'action non testée, plus court chemin dans la carte vers l'état le plus proche qui en a.
- **Carte de priorité attentionnelle** (Itti & Koch ; colliculus supérieur/LIP) : objets chromatiques de taille moyenne cliqués d'abord.
- **Habituation / filtrage sensoriel** : les barres d'état (compteurs, jauges) sont masquées avant de reconnaître un état.
- **Copie d'efférence** : une action sans effet visible dans un état est marquée et n'est plus choisie depuis cet état.

Ajouts génériques décidés avant observation (corrections de défauts signalés par les auteurs) :
- une action suivie de GAME_OVER n'est plus rejouée après 2 morts depuis le même état (défaut de gestion des RESET décrit dans l'article) ;
- une carte par niveau est conservée (mémoire épisodique) ; si le jeu revient à un niveau déjà résolu, le chemin connu vers
  le passage de niveau est rejoué (rappel épisodique).

## Cadre (inchangé par rapport à v1)

25 jeux publics, moteur local, 2 000 actions par jeu (RESET compris), graines 1–3, aucune règle propre à un jeu,
moteur jamais cloné ni interrogé, ACTION7 (annuler) jamais utilisée.

## Biais de développement déclaré

Les résultats agrégés et par jeu de v1 ont été vus. Le mécanisme vient de l'article, pas des jeux. Avant l'évaluation :
tests unitaires sur grilles synthétiques et **une seule** partie de contrôle de la communication sur `ls20` avec la graine 99
(hors graines d'évaluation), sans changement de paramètre ensuite.

## Conditions

`graph` (complet), `graph-flat` (ablation : un seul groupe de priorité), `graph-nomask` (ablation : pas de masque de barres d'état),
`random` (même code et mêmes graines que v1, relancé pour vérifier la reproductibilité). 25 × 3 × 4 = 300 parties.

## Hypothèses et seuils (non modifiables après observation)

- **G1** : `graph` réussit au moins 2 fois plus de niveaux que `random` (moyenne des 3 graines) **et** au moins 1 niveau dans au moins 8 jeux (moyenne des graines).
- **G2** : `graph` réussit au moins 2 fois plus de niveaux que l'agent complet v1 (2,33).
- **G3** (ablation priorité) : `graph-flat` réussit au moins 20 % de niveaux en moins que `graph`.
- **G4** (ablation masque) : `graph-nomask` réussit au moins 20 % de niveaux en moins que `graph`.

Une hypothèse non atteinte est rapportée comme réfutée. Ce mécanisme est une amélioration de l'exploration symbolique,
pas une démonstration d'apprentissage neuronal.

## Écart déclaré avant l'évaluation (partie de contrôle ls20, graine 99)

La partie de contrôle a montré 1 526 états pour 2 000 actions : la barre d'énergie de `ls20` (lignes 61–62) n'était pas masquée.
Cause : le code publié teste `min > taille − 3`, soit une bande de 3 cellules en haut/à gauche mais de 2 en bas/à droite.
Correction : bande symétrique de 3 cellules (`min ≥ taille − 3`), conforme au texte ci-dessus. Aucun autre changement.
Une seconde partie de contrôle (ls20, graine 99) est faite après cette correction ; les seuils G1–G4 restent inchangés.
