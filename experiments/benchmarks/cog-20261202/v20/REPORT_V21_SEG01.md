# REPORT V21 — SEG-01 : segmentation apprise sous l'opérateur d'ABS-03 (pilote borné) — 2026-12-06
Protocole figé : `PREREGISTRATION_V21_SEG01.md` (`freeze-seg01.txt`), code `Seg03` (17/17 contrôles : `seg01/selftest-seg03.txt`), 26 exécutions (8 bras × 3 graines + 2 ablations de fuite), journaux `seg01/P1/`. Lexique 17 (celui d'ABS-03). Entrée : lettres seules.

## Résultats (K3 frontières ; « même effet − différent » = cos(mots différents de même effet) − cos(effets différents))
| bras | graine | K3 | K4 | K6 | K8 | F1 fr. | précision / rappel | grossiss. | segments/vrais | cos même mot | même effet − différent | invar. variante | permut. suit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A exactes | 1/2/3 | 1,00 | 1,00 | 0,99–1,00 | 0,99–1,00 | 1,00 | 1,00 / 1,00 | 1,00 | 1,00 | 1,00 | 0,87 / 0,90 / 0,85 | 1,00 | 1,00 |
| B largeur 3 | 1/2/3 | 0,74–0,84 | 0,43–0,49 | 0,15–0,21 | 0,15–0,19 | 0,17 | 0,14 / 0,22 | 0,00 | 1,40 | 0,61–0,69 | −0,08–0,06 | 0,74–0,81 | 0,31–0,39 |
| C aléatoires | 1/2/3 | 0,16–0,30 | 0,15–0,22 | 0,17–0,19 | 0,14–0,20 | 0,23 | 0,18 / 0,29 | 0,07 | 1,38 | 0,55–0,70 | 0,16–0,22 | 0,28–0,47 | 0,14–0,18 |
| N aucune | 1/2/3 | 0,47–0,61 | 0,27–0,29 | 0,14–0,22 | 0,17–0,20 | 0,00 | – / 0,00 | 1,00 | 0,33 | 0,26–0,34 | 0,04–0,09 | 0,67–0,77 | 0,18–0,22 |
| D statistique | 1/2/3 | 0,99 | 0,95–0,98 | 0,89 / 0,90 / 0,87 | 0,86 / 0,88 / 0,84 | 0,65–0,67 | 0,48–0,50 / 0,99–1,00 | 0,06–0,07 | 1,65–1,71 | 0,93–0,95 | 0,53 / 0,32 / 0,58 | 0,98–1,00 | 0,92–0,98 |
| E appris, opérateur gelé | 1/2/3 | 0,12–0,23 | 0,15–0,19 | 0,12–0,19 | 0,12–0,15 | 0,25–0,42 | 0,15–0,28 / 0,48–0,90 | 0,00–0,01 | 1,89–3,62 | 0,94–1,00 | 0,13–0,37 | 0,59–0,64 | 0,15–0,17 |
| E2 appris, conjoint après pré-entraînement | 1/2/3 | 0,94 / 0,65 / 0,99 | 0,86 / 0,45 / 0,99 | 0,52 / 0,16 / 0,97 | 0,52 / 0,21 / 0,93 | 0,27–0,43 | 0,17–0,28 / 0,70–0,94 | 0,00 | 2,60–3,16 | 0,99–1,00 | 0,08–0,11 | 0,79–0,99 | 0,35–0,99 |
| F appris, conjoint depuis zéro | 1/2/3 | 1,00 / 0,88 / 0,98 | 0,98 / 0,74 / 0,96 | 0,96 / 0,39 / 0,85 | 0,93 / 0,30 / 0,78 | 0,24–0,43 | 0,15–0,28 / 0,64–0,98 | 0,00 | 2,58–3,24 | 1,00 | −0,01–0,05 | 0,86–0,99 | 0,62–0,98 |
| F look=1 (lettre suivante) | 1 | 1,00 | 1,00 | 0,97 | 0,96 | 0,31 | 0,19 / 1,00 | 0,00 | 3,93 | 1,00 | 0,06 | 0,99 | 0,98 |
| F look=2 (toute la séquence) | 1 | 0,99 | 0,94 | 0,80 | 0,72 | 0,36 | 0,23 / 0,76 | 0,01 | 2,51 | 0,95 | −0,03 | 0,96 | 0,94 |

## Verdicts (critères figés, ≥ 2/3 graines)
- **Validité : satisfaite.** A atteint 1,00 de K1 à K8 sur les 3 graines ; N et B restent à K6 ≤ 0,22. La segmentation est donc nécessaire à ce budget, et les performances sont interprétables.
- **Unités fonctionnelles découvertes : aucun bras.**
  - D satisfait (ii) avec cos = 0,93–0,95 et (iii) dans 2/3 graines. Il échoue sur (i), avec K6 0,87–0,90 (≥ 0,90 dans 1/3 graine) et K8 0,84–0,88, et sur (iv), avec F1 0,65 et grossissement 0,07.
  - E échoue sur tout.
  - E2 et F atteignent K6/K8 ≥ 0,90 dans 1/3 graine. Ils échouent sur (iii), avec 0,08–0,11 et −0,01–0,05, et sur (iv).
- **Frontières du générateur retrouvées : aucun bras.**
- **Localisation (critère figé) : F1 < 0,90 et grossissement < 0,90, donc l'échec est dans la segmentation.**
  - Précision : l'échec est une **sur-segmentation**, pas un grossissement. Le rappel est de 0,64–1,00 et la précision de 0,15–0,28 ; il y a 2,6 à 3,9 segments par mot.
  - Les bras appris découpent presque à chaque lettre. L'opérateur absorbe alors la reconnaissance des mots : z porte la position dans le mot, ce qui en fait un automate lettre par lettre.
  - Ces « unités » d'une lettre n'ont pas d'effet fonctionnel propre. Leur cos entre mots de même effet et d'effets différents est le même (−0,01–0,11).
  - Le cos « même mot » de 1,00 est trivial pour des segments d'une lettre ; il ne vaut pas preuve d'unité. Défaut de la mesure (ii), signalé et sans effet sur le verdict.
- **Comparaisons** (règle min > max, Δ ≥ 0,10) :
  - E2 > E : séparation sur K3 (min 0,65 > max 0,23). Un opérateur gelé ne s'adapte pas à un segmentateur qui apprend ; le gel empêche tout progrès.
  - E2 vs F : non séparés.
  - F vs N : K3 séparé (min F 0,88 > max N 0,61), K6 non séparé (F 0,39–0,96).
  - D vs F : K6 non séparés. La mesure d'unité (iii) est séparée en faveur de D (min D 0,32 > max F 0,05).
- **Fuite d'avenir :** look=1 ne change pas la nature de la solution (encore plus fine : 3,9 segments par mot, K8 0,96 sur 1 graine). look=2 (toute la séquence) ne fait pas mieux (K8 0,72). Aucun avantage d'une information future n'est détecté (1 graine).

## Interprétation
1. **Avec la seule perte de réponse, le réseau ne découvre pas d'unités.** Il résout la tâche quand il y parvient (1/3 graines) en traitant chaque lettre comme une unité. C'est la prédiction P5 de la revue stratégique : rien n'impose des constituants à effet propre si l'opérateur peut porter l'état intra-mot.
2. **La segmentation statistique (D) est la plus proche d'unités fonctionnelles** : tous les vrais bords plus des bords parasites, environ 1,7 segment par mot. Les segments qui en résultent ont une représentation stable et partiellement groupée par effet, mais D reste sous le seuil de généralisation.
3. **Un opérateur pré-entraîné et gelé ne peut pas guider la découverte des frontières** par la seule perte de réponse (E). Les états hors distribution produits par un segmentateur encore aléatoire ne donnent pas un gradient exploitable.
4. **Le seul gradient de la réponse ne suffit pas à faire émerger des concepts.** Il faut une pression supplémentaire qui rende les unités préférables : une économie du nombre de compositions, une invariance de forme (parenthésage aléatoire, qui a permis la fermeture dans ACQ neuronal), ou la réutilisation des unités dans une seconde tâche. Ce sont des hypothèses à préenregistrer (SEG-02), sans aucun résultat à ce stade.

Limites : pilote, 3 graines, un lexique, budget 3 000 mises à jour, un seul format de segmentateur (causal, estimateur direct, seuil 0,5).
