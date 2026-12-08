# Préenregistrement — ARC-AGI-3 v9 : synthèse de buts (familles relationnelles étendues), 2 décembre 2026

Rédigé **avant** toute partie d'évaluation de v9. Résultats publiés même s'ils réfutent les hypothèses. Répertoire :
`experiments/benchmarks/arc3-v9-20261202/` (plan : `PLAN.md`). Base : v8 (`../arc3-v8-20261201/REPORT.md` : +12,9 % sur les jeux générés de
test, 0 % sur les 13 jeux réels de validation).

## Motivation
- Littérature 2026 (ARC-AGI-3) : les agents les plus forts induisent des hypothèses **exécutables** sur la dynamique et le but, les
  certifient sur l'historique et planifient dedans (Schema, arXiv 2609.39140 ; modèles exécutables, 2605.05138). Pas de LLM ici : les
  hypothèses viennent d'un langage de relations, et la certification est la preuve de v8 (image du niveau terminé, états non gagnants).
- Diagnostic sur le code des jeux de développement (oracle) : les conditions de victoire réelles sortent de la grammaire (ft09 : contrainte
  de motif local ; r11l : corps dans un anneau pointillé ; ls20 : clé assortie à la porte).

## Mécanisme M9-S (sur v8 ; aucun identifiant de jeu, aucune règle de victoire codée)
Deux familles s'ajoutent à l'espace d'hypothèses de but (`GoalGrammar.extend`, 33 prédicats) :
- `nest(c)` et `nest(every)` : groupes gestaltistes (segments de même couleur et de taille voisine à au plus 1 pixel les uns des autres,
  comme les tirets d'un anneau) ; violation = nombre de groupes de couleur c qui ne contiennent ni ne sont contenus dans un autre groupe c ;
- `pattern(m)` : dans un réseau de tuiles carrées, une icône (cellule de la taille d'une tuile faite de 3×3 sous-cellules uniformes) décrit
  ses 8 voisines ; violation = nombre de voisines dont « a la couleur du centre de l'icône » diffère de « la sous-cellule correspondante a
  la couleur m ».
Complexité a priori : 3 (2 pour `nest(every)`), soit une unité de plus que les relations de base pour la construction (regroupement,
réseau). Toute la machinerie de v8 s'applique inchangée (preuve par l'image du niveau terminé, falsification, test actif, planification).
**Déclaration** : ces familles ont été conçues après lecture des conditions de victoire de jeux de développement (ft09 pour `pattern`,
r11l pour `nest`) ; le gain sur ces jeux ne prouve rien sur la généralisation, que seuls les jeux de validation peuvent indiquer.
Ablation : `v9-nosynth` = v8 exactement (vérifié) ; les parties d'évaluation de v8 (mêmes graines) servent d'ablation.

## Statut des données
Développement : 60 jeux générés `dev-*` (graines 96–98), 12 jeux réels de développement (graines 4–13). Les 13 jeux réels tenus à l'écart et
les 56 jeux générés de test sont des **jeux de validation réutilisés pour la 9e fois** ; aucune de leurs images ni de leur code n'a été
examiné.

## Évaluation (après figement par addendum)
| Mode | 13 jeux réels de validation | 12 jeux réels de développement | 56 jeux générés de test |
|---|---|---|---|
| `v9` | graines 4–13 | graines 4–13 | graines 1–3 |
Références : `rcrn` (v3), `v6`, `v7`, `v8` (mêmes graines). 2 000 actions ; délais 1 800 s (réels) / 600 s (générés).

## Hypothèses (seuils fixés avant mesure ; niveaux = somme sur les jeux de la moyenne sur les graines)
- **H1 (principale)** : 13 jeux réels de validation, `v9` ≥ 1,15 × `v8` (10,10 → 11,62) et IC 95 % bootstrap apparié (jeux) de v9 − v8 > 0.
- **H2** : mêmes jeux, `v9` ≥ 1,25 × `rcrn` (9,50 → 11,88) et IC > 0.
- **H3 (non-régression)** : 56 jeux générés de test, `v9` ≥ 0,95 × `v8` (228,3 → 216,9).
- **H4** : 25 jeux réels (validation + développement, graines 4–13), IC 95 % de v9 − v8 > 0.
- **H5** : 13 jeux de validation, niveaux au-delà du premier, `v9` ≥ 1,5 × `v8` (3,10 → 4,65).
Décrits sans hypothèse : jeu par jeu, RHAE approché, actions du niveau 1, erreurs internes.
