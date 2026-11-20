# Évolution minimale de RCRN (FI + SM) — rapport honnête

Critères fixés avant tout entraînement : `PREREGISTRATION.md`. Tableaux : `evolution_results.md`, `residual_evolved.md`. 3 graines, mêmes données/budget (24 epochs, n = 500) ; jeux de test et métriques d'origine inchangés ; un seul réglage essayé (p = 0,3).

## Verdict des critères
| critère | A+SM | A+FI | A+FI+SM |
|---|---|---|---|
| **P1** S1 bout-en-bout ≥ 0,60 et ≥ meilleure baseline + 0,40 | NON (2 %) | **NON (25 %, de 0 à 63 % selon la graine)** | NON (7 %) |
| P2 étages ≥ 0,90 sur S1 | NON | NON (arg. A 79, arg. B 88, structure 81, opération 95) | NON |
| P3 non-régression (IID physique et IID principal ≥ 0,97) | oui | oui | oui |
| P4 attribution | SM : +0,02 → ne contribue pas | FI : +0,25 → contribue au seuil, mais intervalles min–max qui se touchent (0 contre 0–63) : pas « net » | synergie −0,18 : SM annule en partie FI |

**Conclusion : le critère principal n'est satisfait par aucune variante. L'évolution minimale ne suffit pas à transférer la soustraction du physique au temporel.** Le transfert de bout en bout reste ≈ 0 à 25 % ; P5 (chaînes de 2, COMPOSITIONAL) n'est pas résolu, comme annoncé : COMPOSITIONAL 40 → 42/45/46 % (écarts dans le bruit des graines), CEST-15 reste rouge.

## Ce qui a réellement changé (effets partiels, à ne pas surinterpréter)
- FI améliore les étages de SÉLECTION portés par le mot de relation : argument B 57 → 88 %, structure 50 → 81 %, opération 79 → 95 % (moyennes, graines très variables). Le calcul reste à 100 %.
- Régime principal : NEW_SURFACE 82 → 91 % (FI) et 98 % (FI+SM) — non pré-enregistré comme critère d'efficacité, mentionné car cohérent avec la même cause (moins de dépendance aux jetons de surface). Aucune régression sur IID ni contrôles.
- SM seul n'apporte rien sur le transfert.

## Ce que le diagnostic résiduel montre (lecture seule, aucun réglage fait dessus)
Sur les modèles FI, remplacer TOUS les jetons de S1 par des jetons physiques redonne 100 % partout (donc la structure est correcte et le calcul aussi). Ce qui reste en cause :
- **le sujet de l'objectif/du fait de base** (argument A 79 → 100 % en le remplaçant) : le vecteur d'objectif est composé du jeton d'objectif ET du sujet, deux jetons nouveaux, et n'est pas dans le canal relationnel ;
- **le prédicat du fait de base** (AT_TIME, jamais vu en raisonnement ; l'entraînement n'a que HAS_VALUE) : le descripteur ρ du fait de base dépend lui-même d'un jeton nouveau ;
- **le jeton d'objectif** (structure, surtout avec SM).
Le gain appris du canal concept reste petit (|g| ≈ 0,05) : le modèle n'utilise presque plus κ, mais les jetons nouveaux entrent encore par le vecteur d'objectif et par le prédicat du fait de base.

## Ce qu'on peut et ne peut pas conclure
- **Établi** : (i) l'échec du transfert est de la dépendance aux jetons, pas un défaut de calcul ni de structure relationnelle sur S1 ; (ii) factoriser l'interface de décision autour du mot de relation réduit cette dépendance sur le chemin du MODIFICATEUR (opération, argument B) ; (iii) cela ne suffit pas, car la dépendance subsiste sur les chemins objectif et fait de base.
- **Non établi** : que les opérations apprises soient devenues de « véritables abstractions opératoires » transférables. Le seul cas favorable (A+FI, une graine à 63 % sur S1) n'est pas reproduit par les deux autres.
- **Limites** : 3 graines ; monde synthétique ; le test strict suppose qu'un jeton d'objectif jamais vu (GOAL_ARRIVAL_TIME) puisse être interprété sans ancrage — aucune architecture ne le peut sans information supplémentaire sur son sens ; la généralisation de LONGUEUR (chaînes de 2) est un problème distinct, non traité ; le transfert n'a été testé que dans le sens physique → temps.

## Suite possible (NON implémentée : exigerait un nouveau pré-enregistrement, pour ne pas s'adapter au test)
1. Dériver le rôle « fait de base / modificateur » de la STRUCTURE du graphe (arêtes AFTER, consommé, dérivé) plutôt que d'un jeton de prédicat.
2. Construire le vecteur d'objectif sans le sujet (le lien objectif↔fait étant déjà porté par la relation ABOUT).
3. Un protocole où le sens d'un jeton d'objectif nouveau est ancré par un peu de supervision déclarative, ou renoncer à cette partie du test strict.
4. Traiter la généralisation de longueur séparément (entraînement avec profondeurs variées dans UN domaine, test dans l'autre).
