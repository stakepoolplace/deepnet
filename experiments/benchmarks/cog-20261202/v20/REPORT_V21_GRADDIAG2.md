# V21 — GRADDIAG-2 : effets réels des mises à jour sur sauvegardes complètes (rapport, partie ROUTE-01 ; 2026-12-08, nuit)

**Cadre.**
- Préenregistrement `PREREGISTRATION_V21_GRADDIAG2.md`, gelé (`hcmt/graddiag2/freeze.txt`) avant toute lecture.
- Outil `HcmtStepReplay` ; analyse `hcmt/graddiag2/analyse.py` ; sorties `RT-*.txt`, `analyse_route.txt`, empreintes `outputs_sha256_route.txt`.
- 30 sauvegardes complètes ROUTE-01 (R0/R1 × 3 graines × 1 500, 3 000, 4 500, 6 000, 9 000), 2 lots sources par type, soit 90 pas par condition.
- **Diagnostic.** Pas isolés, sans simulation de trajectoire ni attribution causale.
- La partie J2R sera ajoutée après la fin de J2R (PC de Gabin).

## 1. Contrôles
- **N0** : le déplacement nul donne ΔL = 0 exactement dans les 180 essais.
- Tous les pas réels réduisent la perte du lot source (90/90 dans chaque condition et chaque direction).

## 2. Résultats agrégés (f = 0,1 ; « détecté » selon N1 contre la direction aléatoire de même norme)
| Condition | Direction | Généralisation même type (lots indépendants) | Interférence détectée (f = 0,1 et 1) | Bénéfice croisé détecté |
|---|---|---|---|---|
| R0 | ADAM_REEL | 50/90 | 28/180 | 18/180 |
| R0 | GRAD (même norme) | 63/90 | 16/180 | 48/180 |
| R0 | ADAM_NEUF (norme propre) | 71/90 | 23/180 | 47/180 |
| R1 | ADAM_REEL | 44/90 | **48/180** | **3/180** |
| R1 | GRAD (même norme) | 60/90 | 14/180 | 37/180 |
| R1 | ADAM_NEUF (norme propre) | 76/90 | 30/180 | 35/180 |

**Lecture des directions.**
- cos(ADAM_REEL, ADAM_NEUF) vaut 0,12–0,46 (médiane 0,30–0,31). Le pas réel est dominé par les moments accumulés (β1 = 0,9), c'est-à-dire par l'historique **mélangé** des trois types.
- L'attribution d'un pas réel « au type source » est donc faible. ADAM_NEUF a sa propre norme, environ 4–5 fois celle du pas réel : sa comparaison n'est pas à norme égale. La comparaison à norme égale est ADAM_REEL contre GRAD.

**Paires d'interférence (ADAM_REEL, ↑ à f = 0,1 et f = 1, sur 30 essais par paire).**
- R0 : COMP→ASSOC 10, CTX→ASSOC 7, ASSOC→CTX 5, les autres 2.
- R1 : COMP→ASSOC 15, CTX→ASSOC 14, ASSOC→COMP 8, ASSOC→CTX 4, CTX→COMP 4, COMP→CTX 3.

## 3. Réponses descriptives (questions préenregistrées)
- **Q2 (R0) — les pas COMP généralisent-ils ?**
  - Partiellement : 2 à 5 sur 6 selon le point (13/30 au total), avec fréquemment une hausse de la perte ASSOC (10/30).
  - Les pas ASSOC et CTX n'augmentent la perte COMP que rarement (2/30 chacun). **Rien n'indique que l'échec de COMP dans R0 s1 vienne d'un écrasement de COMP par les autres types.**
- **Q3 (R0 contre R1).**
  - Sous routage oracle, les pas réels interfèrent **plus souvent** (48 contre 28) et ne produisent presque plus de bénéfices croisés (3 contre 18).
  - Les gradients directs, eux, ne changent pas (14 contre 16).
  - Avec moins de parties communes, l'état d'Adam porte des directions moins partagées entre types. **La réduction d'interférence de gradients n'explique donc pas, à elle seule, le gain de R1 sur COMP.** Ce gain coïncide avec davantage d'interférence mesurée sur les autres types (ASSOC).
  - C'est compatible avec la pénalité ASSOC de RT-2, sans la démontrer.
- **Q1 et Q4** portent sur J2R : en attente.
- **État d'Adam.** À norme égale, le gradient direct généralise mieux que le pas d'Adam réel (63 contre 50 ; 60 contre 44) et interfère moins (16 contre 28 ; 14 contre 48). Cela décrit l'effet des moments accumulés sur un pas isolé, **pas un défaut de l'optimiseur** : la trajectoire n'est pas simulée, et l'optimiseur n'est pas modifié.

## 4. Limites
- Pas isolés.
- Les effets sont de l'ordre de 10⁻³ en perte à f = 0,1.
- Deux lots sources par type et par point ; un monde.
- Aucun point « de régression » n'est retenu pour ROUTE : aucune régression marquée entre sauvegardes, hors ASSOC non acquis.
