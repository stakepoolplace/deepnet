# Préenregistrement — ARC-AGI-3 v8 : preuve de but observée, confirmation et effets de clic situés (1er décembre 2026)

Rédigé **avant** toute partie d'évaluation de v8 (jeux réels de validation, jeux générés de test, ablations). Les résultats seront publiés
même s'ils réfutent les hypothèses. Répertoire : `experiments/benchmarks/arc3-v8-20261201/`. Base : v7 (`ARC3_V7_PREREGISTRATION_2026-12-01.md`,
rapport `experiments/benchmarks/arc3-v7-20261201/REPORT.md` : aucun gain mesurable de v7 sur les jeux de validation).

## Diagnostic de développement qui motive v8 (jeux de développement seulement)
1. **L'image du niveau gagné n'était jamais observée.** Le moteur ARC-AGI-3 renvoie pour chaque action une liste d'images ; quand une
   action termine un niveau, l'avant-dernière image montre le niveau terminé, la dernière le niveau suivant. Les passerelles ne
   transmettaient que la dernière. L'inférence du but reposait donc sur l'état *précédant* l'action gagnante (« extrémité »), un
   substitut qui discrédite les buts binaires (« l'objet est dans le cadre ») : l'état précédent est à égalité avec les autres.
   Sur les images de victoire capturées (12 jeux réels de développement), les prédicats nouvellement satisfaits désignent souvent le but
   (bp35 `clear(7)`, ls20 `inside_all(9,5)`, ka59 `inside_all(14,4)`, lp85 `approach_all(11,11)` à chaque niveau).
2. **L'ordre des états comptait les égalités comme du hasard**, ce qui discrédite aussi les buts binaires.
3. **Boucle de planification** (ka59) : une hypothèse crédible déjà satisfaite était replanifiée sans fin vers « un autre état qui la
   satisfait », ce qui épuisait le budget d'imagination du niveau en ~300 actions ; une hypothèse satisfaite dès le début d'un niveau
   restait poursuivie alors qu'un niveau ne commence jamais terminé.
4. **Action de validation jamais essayée au bon moment** (jeux générés avec « submit ») : l'agent explorait tout l'espace d'états (128,
   256 ou 512 états) sans appuyer sur la touche de validation dans l'état but, parce que cette touche « ne change rien » ailleurs.
5. **Effet d'un clic dépendant du lieu** (jeux générés de copie) : un panneau de référence montre les mêmes objets que la zone de jeu
   sans réagir ; la règle de clic apprise par couleur devenait contradictoire et la planification aveugle.

## Mécanismes de v8 (sur v7 ; aucune règle propre à un jeu, aucun identifiant de jeu)
- **Observation** : `scripts/arc3_bridge2.py` et `scripts/arc3_gen2.py` ajoutent le champ `penult` (avant-dernière image de la liste
  renvoyée par le moteur ; pour les jeux générés, l'image du niveau terminé). Les passerelles figées ne sont pas modifiées ; v6 et v7
  ignorent ce champ (reproduction à l'identique vérifiée).
- **M8-G — preuve de but tirée des observations** (`GoalGrammar.onWin`, `levelStart`) :
  (a) image du niveau terminé : facteur de Bayes log((1 − ε)/q) si le prédicat y vaut 0, log ε sinon (ε = 0,05 ; q = fréquence lissée
  de V = 0 parmi les états visités du niveau) ; remplace l'extrémité de l'état précédent ;
  (b) ordre des états sur les seules paires informatives (sans égalité), tempéré par leur proportion ;
  (c) un niveau ne commence jamais terminé : log ε pour chaque prédicat satisfait dans le premier état d'un niveau ;
  (d) correctif : pas de plan de valeur vers une hypothèse déjà satisfaite dans l'état courant.
  Ablation : `v8-nogoal` (a–c retirés ; d reste, c'est un correctif).
- **M8-C — confirmation d'un état but** : quand l'hypothèse poursuivie est satisfaite sans que le niveau soit terminé, l'agent essaie
  d'abord les actions simples non testées de cet état qu'aucun modèle ne prédit modifier l'état (touche de validation), avant de la
  relâcher. Ablation : `v8-noconfirm`.
- **M8-K — effets de clic situés** (`ObjectModel.located`) : chaque clic sur un objet est mémorisé avec son issue ; un clic est prédit
  réagir comme le clic mémorisé le plus proche sur un objet de même sorte (couleur, taille), dès que ce prédicteur est fiable pour cette
  sorte ; les clics sans effet ne contredisent plus la règle de couleur. Ablation : `v8-noloc`.

Écarts assumés à la mission v7 : les phases B, C (synthèse de buts par DSL), E et F ne sont toujours pas implémentées ; les mécanismes
ci-dessus corrigent des déficits de perception, d'inférence et de modèle mesurés en développement.

## Statut des données
- Développement : 60 jeux générés `dev-*` (graines 96–98) et 12 jeux réels de développement (graines 4–13). Images examinées : images de
  victoire et de début de niveau 2 de ar25, bp35, dc22, ft09, ka59, ls20, r11l, sc25 ; paramètres des jeux générés de développement.
- Les 13 jeux réels tenus à l'écart et les 56 jeux générés de test ont servi à évaluer v1–v7 : ce sont des **jeux de validation**, pas un
  test indépendant. Aucune de leurs images n'a été examinée ; aucun n'a été joué par v8.
- Le générateur et ses familles sont inchangés (`arc3_gen.py`, empreinte v5).

## Évaluation (après figement par addendum)
| Mode | 13 jeux réels de validation | 12 jeux réels de développement | 56 jeux générés de test |
|---|---|---|---|
| `v8` | graines 4–13 | graines 4–13 (parties de développement, même code) | graines 1–3 |
| `v8-nogoal`, `v8-noconfirm`, `v8-noloc` | graines 4–8 | graines 4–8 | graines 1–3 |
Références existantes : `rcrn` (v3), `v5`, `v6`, `v7` (mêmes graines). 2 000 actions ; délai 1 800 s (réels), 600 s (générés) ;
erreur ou délai = 0 niveau. Jeux générés d'abord, puis jeux réels (4 en parallèle).

## Hypothèses (seuils fixés avant mesure ; « niveaux » = somme sur les jeux de la moyenne sur les graines)
- **H1 (principale)** : 13 jeux réels de validation, `v8` ≥ 1,15 × `v7` (10,10 → 11,62) et IC 95 % bootstrap apparié (sur les jeux) de v8 − v7 > 0.
- **H2** : mêmes jeux, `v8` ≥ 1,25 × `rcrn` (9,50 → 11,88) et IC > 0.
- **H3** : 56 jeux générés de test, `v8` ≥ 1,15 × `v7` (202,3 → 232,6) et IC > 0.
- **H4 (M8-G)** : jeux générés de test, `v8-nogoal` ≤ 0,95 × `v8`.
- **H5 (M8-C)** : jeux générés de test, `v8-noconfirm` ≤ 0,95 × `v8`.
- **H6 (M8-K)** : jeux générés de test, `v8-noloc` ≤ 0,95 × `v8`.
- **H7 (transfert du but au-delà du niveau 1)** : 13 jeux réels de validation, niveaux au-delà du premier (somme des max(0, niveaux − 1)),
  `v8` ≥ 1,5 × `v7`.
Décrits sans hypothèse : ablations sur les jeux réels (graines 4–8), score RHAE approché, actions par niveau, jeu par jeu, erreurs
internes. Aucune absence de significativité n'est présentée comme une absence d'effet.
