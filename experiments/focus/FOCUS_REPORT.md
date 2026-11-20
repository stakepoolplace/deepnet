# Moteur de zoom attentionnel générique — rapport honnête

Critères : `PREREGISTRATION.md` (+ 2 amendements documentés, résultats d'origine conservés : `e1e2_results_v1_FAILED.md`, `e3e4_results_v1_FAILED.md`). Tableaux : `e1e2_results.md`, `e3e4_results.md`, `e5_e6_results.md`. Anciens benchmarks, jeux de test et seuils inchangés ; CEST-15 d'acceptation reste ROUGE (0,375 < 0,50).

## Ce qui est livré
- `fr.rcrn.focus` : `FocusGraph` (graphe typé quelconque : multi-parents, transversaux, cycles), `ZoomEngine` (focale = distribution sur les nœuds ; ρ = Σ_m w_m f P_1…P_m, directions par saut reste/monter/descendre/latéral, profil de résolution libre et continu, portes apprises par type de relation), `FocusAttention` (a_i = softmax(q·k_i/√d + β·log(ρ_i+ε)) : distance de diffusion bornée, influence résiduelle garantie), `FocalComposer` (émergence d'une focale), `FocalMemory` (rappel sans réentraînement). Le moteur ne lit aucun nom ni domaine ; seule `ZoomBinding` (liaison CEST) connaît les faits.
- 20 tests ZOOM (zoom avant/arrière, latéral, focales multiples, modification des poids d'attention, influence hors foyer, création dynamique, réutilisation d'une focale, invariance aux noms, sensibilité à la structure, plusieurs domaines, cycles et graphes non arborescents, conservation de l'information, zoom continu, gradients exacts) + gradients exacts des variantes Z0 et Z2.

## Résultats par hypothèse (CAPACITÉS, mondes structurels)
| | résultat |
|---|---|
| E1/E2 navigation, attention | **v1 ÉCHEC** (2 sauts : 6 % et 1 %) : noyau décroissant + directions stationnaires. **v2** (amendement) : 0,98–1,00 sur domaines de test plus profonds, 1 à 2 sauts. M1+ (traits 2 sauts fournis à la main) = 1,00 aussi : l'apport est l'AUTOMATISATION de la composition de sauts, pas une capacité nouvelle. Ancien moteur à 1 saut (M1) : 0,26 / 0,14 sur OUT2 / SIB. |
| E3 création | v1 échec (prototypes mémorisés, porte sur la moyenne seule). v2 : embedding retrouve le prototype 1,00 (aussi bonne que la moyenne simple, pas meilleure) ; structure 100 % ; **porte 0,82 (0,76–0,89) : H3b NON satisfaite** (seuil 0,90). |
| E4 rappel | v2 : 1,00 contre 0,32 sans mémoire, poids strictement inchangés (v1 : 0,19, échec). |

Ces tests prouvent que le mécanisme PEUT naviguer, créer et rappeler. Ils ne disent rien de l'utilité d'une abstraction apprise.

## E5 — transfert physique → temporel (monde CEST + ontologie de fond, physique seul, 3 graines)
| | A | C | A+FI | **Z0** | Z0-p0 | Z2 |
|---|---|---|---|---|---|---|
| S1 bout-en-bout (critère ≥ 0,60 et ≥ meilleure baseline + 0,40) | 0 | 14 | 25 | **67 (0–100)** | 17 | 61 (0–100) |
| TEMPORAL_RELWORDS complet (jeu d'origine) | 0 | 8 | 9 | 32 | 8 | 30 |
| chaînes de 2 (S3/S4) | 0 | 0 | 0 | 0 | 0 | 0 |

- **P1 formellement satisfait pour Z0 (0,67)**, mais INSTABLE : une graine à 0 %, deux à 100 %. Selon ma règle d'interprétation (écart « net » seulement si les intervalles ne se chevauchent pas), l'écart avec A+FI (0–63) n'est PAS net. Z2 : 0,61 < 0,65 → P1 non satisfait.
- **P2 NON satisfait** : argument A et B à 100 %, mais « structure » 83 % (une graine à 50 %) et opération 85 %.
- **P4 NON satisfait** (opération sur TEMPORAL_NATIVE avec l'ontologie correcte : 0,55 < 0,90). **Mais la décision suit le graphe** : avec l'ontologie PERMUTÉE (BEFORE_BY/AFTER_BY échangent leur abstraction), la précision tombe à 0,05 pour Z0 et 0,02 pour Z2 (sous le hasard : l'opération s'inverse) ; avec l'ontologie supprimée : 0,14 / 0,20. Les baselines n'utilisent pas l'ontologie (≈ 0,22–0,28, insensibles). Écart correcte − permutée = 0,50 pour Z0 (seuil exactement atteint, mais la condition « correcte ≥ 0,90 » échoue).
- **P5** : l'anonymisation des feuilles contribue : S1(Z0) − S1(Z0-p0) = +0,50 (Z0-p0 : 0,17).
- **P3 (non-régression) : physique seul satisfait (IID 100 %) ; régime principal NON satisfait pour Z0 (IID 0,93 < 0,97) et Z2 (0,91)**. L'anonymisation coûte de la précision sur le domaine d'entraînement ; Z0-p0 est à 100 %.

## E6 — compositionnel (régime principal, jeu d'origine, critère CEST-15 = 0,50 inchangé)
A 40, C 38, D 28, **Z0 30, Z0-p0 40, Z2 20** : aucun gain, Z2 est même plus faible. **Critère non atteint ; la généralisation de longueur n'est pas traitée** (les chaînes de 2 restent à 0 % dans E5).
Par ailleurs : NEW_SURFACE 82/77/83 (A/C/D) → 95 (Z0), 99 (Z0-p0), 91 (Z2) — gain net hors critères pré-enregistrés (cohérent avec la réduction de la dépendance aux jetons).

## E4c / E3c — focales dans CEST (Z2)
- Rappel en session de convention : **0,90 (0,71–100) avec mémoire, 0,50 sans** (critères ≥ 0,90 et ≤ 0,60 : satisfaits, de justesse ; D : 94,3 % / 47,0 %). Une graine à 0,71 : pas de supériorité sur D.
- Focales créées : 2,28 nœuds par épisode IID ; leur effet fonctionnel propre n'est pas isolé (Z2 n'est pas meilleur que Z0 sur le transfert ; plus faible sur IID et sur la composition).

## Ce qu'on peut conclure
1. Un moteur générique de focalisation à zoom (aucun domaine dans le code), vérifié par tests et gradients, existe et fonctionne comme capacité : navigation multi-sauts, attention modulée par la focale, création et rappel de focales sans réentraînement.
2. **Premier résultat positif de transfert de l'étude** : Z0 transfère sur S1 (0,67 contre ≤ 0,25), et SURTOUT les décisions de Z suivent la structure du graphe (permuter l'ontologie inverse l'opération). C'est la preuve la plus nette que le modèle exploite des relations plutôt que des jetons. L'anonymisation des feuilles en est une condition (+0,50).
3. **Ce n'est pas encore une abstraction opératoire robuste** : instabilité entre graines (0/100/100), opération à 0,55 sur les mots temporels natifs, structure à 83 %, non-régression non tenue en régime principal, composition non améliorée.
4. **Limites majeures** : l'ontologie est une connaissance DONNÉE (arêtes « BEFORE_BY est un decrease », etc.) écrite à la main ; le test mesure si le moteur sait l'exploiter, pas s'il la découvre. 3 graines. Monde synthétique. Les amendements E1–E4 ont été décidés après lecture de résultats sur des mondes synthétiques (documentés, critères inchangés, échecs v1 conservés).
5. Création de focale : la porte reste mal calibrée (0,82) ; aucune preuve qu'une focale créée soit plus utile qu'un simple contexte.

## Suite possible (nouveau pré-enregistrement requis)
Stabiliser le transfert (instabilité par graine : plus de graines, schedule d'anonymisation) ; réduire le coût IID de l'anonymisation ; traiter la longueur de chaîne séparément ; apprendre des arêtes d'ontologie au lieu de les fournir ; isoler l'effet fonctionnel d'une focale créée.
