# Addendum — figement de v5 (30 novembre 2026)

Rédigé après le développement et **avant** toute partie sur les jeux générés de test et sur les jeux ARC-AGI-3 réels.
Il ne modifie ni les hypothèses, ni leurs seuils, ni les conditions de `ARC3_V5_PREREGISTRATION_2026-11-30.md`.

## Code figé (sha256)

| Fichier | sha256 |
|---|---|
| `scripts/arc3_gen.py` (générateur, inchangé depuis `SPLIT.md`) | `5c67d4d670b57c0c444fd09a8a2694ac777cdc2c170ee41407545241886d27cd` |
| `scripts/arc3_bridge.py` | `5eff83635359c414045b8b43bbea6a175a5b78e112a07a085fce98ff92d232c2` |
| `ArcAgent.java` | `2297d7d46037df0ab8a0f19fb3e38881da667fd262a1c8005b298b46fdb30390` |
| `ArcNet.java` | `6731fcd3f20ed1a08b7c098ca96481983305a5363e19bbb813c4cab4ed05c89d` |
| `CognitiveMap.java` | `4da35a5664972690c754c4808fe1fb427eb0e08e393dde2d795b25b40a095133` |
| `Goal.java` | `01a7857ee1744d5509dd692f9d00238655046b87a69cbff47f17bb0b4fd510f6` |
| `GoalGrammar.java` | `ac6901459820d00cdcd307e8768ddb594fe87283181e2735a24dc76f18625159` |
| `GoalModel.java` | `c572b2376b20e0815e342ea21e9fe647532820ec3f4870136d78b9da222424c2` |
| `Hedge.java` | `0dbd31557b0a372f612e953ec0f62cac92ef3453f3d8415b36109725250f3571` |
| `ObjectModel.java` | `d8e1142b2fc26142b4b4fa1804c41a4a4258b325c9bd103d671f91d4c47ca808` |
| `WorldModel.java` | `b8c24c5f225f869d1e17ca552e4d393437abe34093a0414df066a5539755aca1` |

Les fichiers Java sont dans `src/main/java/fr/rcrn/arc/`.

## Développement (jeux générés de développement uniquement)

- Seuls les jeux `dev-000` à `dev-059` ont été joués, avec les graines 96–98, et 96 seule pour les ablations.
- Aucun jeu de test et aucun jeu ARC réel n'a été joué.
- Données : `experiments/benchmarks/arc3-v5-20261130/dev/` ; résumé : `python3 dev/summary.py`.

| Configuration | Niveaux par jeu | Niveaux ≥ 2 par jeu | Jeux avec au moins un niveau |
|---|---|---|---|
| v3 (`rcrn`) | 2,01 | 1,19 | 82 % |
| v4 | 1,98 | 1,16 | 82 % |
| v5 a (première version) | 2,45 | 1,63 | 82 % |
| v5 b (preuve d'extrémité, panneaux, complexité) | 2,92 | 2,09 | 83 % |
| v5 c (b + vitesse, plafond d'imagination 20 000) | 2,82 | 1,98 | 83 % |
| **v5 d (figée : plafond 60 000)** | **2,90** | **2,07** | 83 % |

Ablations, graine 96 seulement, comparées à v5 c à la même graine (2,82 niveaux par jeu) :

| Ablation | Niveaux par jeu |
|---|---|
| `v5-notransfer` | 2,93 |
| `v5-fixedgoal` | 2,40 |
| `v5-nometa` | 2,90 |
| `v5-nonet` | 2,53 |

Observation consignée **avant le test** : en développement, le transfert entre niveaux et le métacontrôle ne font pas gagner de
niveaux. Les hypothèses H2 et H4b paraissent donc fragiles.

Dans *bascule+copier*, la récompense de surprise pousse EXP3 vers le bras « clic aléatoire » (p ≈ 0,9), alors que le clic
central gagne plus souvent le niveau 1. La récompense est conservée telle que préenregistrée.

## Changements faits pendant le développement (déclarés)

1. **Modèle d'effets relatif** (`ObjectModel`) :
   - séparation figure/fond : les couleurs qui couvrent au moins 15 % de la trame sont du fond, ce qui évite qu'un sol dessiné en
     cases soit pris pour des objets ;
   - une couleur n'est apprise comme franchissable que d'après les pixels d'arrivée, et non d'après les espaces franchis entre deux
     cases ;
   - une table de couleurs commune à tous les clics sert de repli ;
   - seuil de fiabilité : 0,75 (Laplace).
2. **Preuve des prédicats de but** (`GoalGrammar`) : la vraisemblance d'ordre bruité est remplacée par deux preuves.
   - Raison : les distances observées dans le graphe exploré suivent l'ordre d'exploration (une chaîne), et non la proximité du
     but. Par exemple, `dev-036` compte 123 distances distinctes pour 214 états.
   - (a) **Extrémité** de l'état qui précède la victoire : son quantile u parmi les états visités. Sous le prédicat, la densité est
     exp(−u/κ)/κ avec κ = 0,02 ; sous le hasard, u est uniforme.
   - (b) **Classement** par distance observée, contre une alternative monotone (exactitude uniforme sur [0,5 ; 1]), avec N_eff ≤ 40.
3. **A priori d'Occam** : complexité = 1 + nombre de couleurs en argument.
   - Prédicats globaux et prédicats « toutes couleurs » : 1 ; unaires : 2 ; relations de même couleur : 2 ; autres : 3.
   - Seuil de crédibilité τ = 1 ; réfutation : −3 par état atteint sans victoire.
4. **Prédicat non évaluable** : en l'absence de panneaux détectés, la violation vaut 1 000 au lieu de 0. C'est une correction de
   défaut : 0 comptait comme « but atteint » et réfutait à tort le bon prédicat.
5. **Perception v5** : dans le masque de barre d'état, les jumeaux sont des formes identiques quelle que soit leur couleur
   (indicateurs à deux couleurs). Le masque de v3 et v4 est inchangé.
6. **Vitesse seulement** :
   - tampon de segmentation partagé (v3 vérifiée identique, mêmes niveaux et mêmes actions) ;
   - calcul du seul prédicat poursuivi pour les états imaginés (égalité vérifiée par test) ;
   - plafond déterministe de 60 000 états imaginés par niveau.
7. **Environnement** : le répertoire temporaire de session a été effacé par le système.
   - `arc-agi` 0.9.10 (arcengine 0.9.3) a été réinstallé dans `~/.cache/rcrn-arc3/`, avec les mêmes versions des 25 jeux qu'en
     v1–v4 (`GAMES.txt`).
   - Seuls les chemins des scripts d'exécution ont changé.

La grammaire n'a pas été étendue : mêmes familles de prédicats, même sens. Les modes, les graines et les seuils de
l'évaluation sont ceux du préenregistrement.

## Ordre d'exécution

1. Jeux générés de test : `run-gen.sh`, 1 176 parties.
2. Ensuite seulement, jeux ARC réels : `run-real.sh`, 500 parties, 4 en parallèle, sans autre calcul simultané.
3. Analyse : `analyze.py`, écrit avant toute partie de test.
