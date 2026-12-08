# RAPPORT V21 — HCMT REP-LOC : quelles représentations TREE doit-il recevoir ? (L0–L3) — 2026-12-07
- **Statut** : diagnostic exploratoire, préenregistré après le pilote 1 et avant toute exécution (`PREREGISTRATION_V21_HCMT_REPLOC.md`, empreintes `hcmt/reploc/freeze.txt`).
- **Exécution** : 30/30 exécutions (5 bras × mondes 1–3 × graines 1–2, COMP, unités fournies, 4 000 maj., capacité appariée), 15 en local et 15 sur le PC de Gabin (BelowNormal) ; aucune erreur.
- **Fichiers** : analyse `hcmt/reploc/analyse.py` (écrite avant les résultats) → `analyse.txt`.
- **Contrôle de reproductibilité** : L0 reproduit exactement le bras E du pilote 1 exécution par exécution (classes différentes, chemin L0 inchangé).

## 0. Verdict
| Contraste | VAL | TEST_STRUCT | Verdict |
|---|---|---|---|
| R1 = L1 − L0 (TREE sur états conceptuels contextualisés C) | −0,593, 6/6 | −0,666, 6/6 | **soutenu (−)** : la contextualisation par l'attention entre unités détruit la composition |
| R1′ = L1′ − L0 (unités non locales, calculées sur les états de jetons du préfixe) | +0,012 | −0,005 | **pas de différence détectée** : le masque local n'est pas nécessaire |
| R2 = L2 − L0 (local + projection apprise de C) | −0,037 | −0,123 [−0,395 ; 0,052] | **non soutenu** (dégradation moyenne, due surtout à une exécution, w1 s2 : 0,75/0,24) |
| R3 = L3 − L1 (noyau stable appris à partir de C) | −0,026 | −0,034 | **non soutenu** : le noyau appris ne restaure rien |
| R4 = L3 − L0 | −0,618 | −0,700 | soutenu (−) |

## 1. Résultats par bras
| Bras | TRAIN | VAL | TEST_COMBOS | TEST_STRUCT | Évaluable | Sans TREE |
|---|---|---|---|---|---|---|
| L0 E local | 0,99 | 0,98 | 0,95 | 0,90 | 6/6 | −0,27 |
| L1 C | 0,38 | 0,39 | 0,25 | 0,23 | 0/6 (non apprenable dans le budget) | −0,03 |
| L1′ E non local | 0,99 | 0,99 | 0,95 | 0,90 | 6/6 | −0,26 |
| L2 E + W·C | 0,94 | 0,94 | 0,85 | 0,78 | 5/6 | −0,25 |
| L3 noyau S + contexte K | 0,36 | 0,36 | 0,28 | 0,20 | 0/6 | −0,02 |

Par exécution (VAL/TEST_STRUCT) : `hcmt/reploc/analyse.txt`. Monde 2 graine 1 reste le plus difficile (L0 0,90/0,60 ; L1′ 0,96/0,63).

## 2. Représentations reçues par TREE (moyennes sur 6 exécutions)
| Bras | cos même mot (contextes différents) | cos synonymes / autres | sonde fonction / pente / décalage | contamination voisin / changement propre | sonde « unités » appliquée à TREE(a, b) → g∘f | sonde sur TREE |
|---|---|---|---|---|---|---|
| L0 | **1,000** | 0,96 / 0,09 | 1,00 / 1,00 / 1,00 | **0,000** / 0,91 | **0,87** | 1,00 |
| L1 | 0,86 | 0,87 / 0,74 | 0,79 / 0,56 / 0,68 | 0,09 / 0,22 | 0,13 | 0,15 |
| L1′ | 0,97 | 0,73 / 0,07 | 1,00 / 1,00 / 1,00 | 0,03 / 0,92 | 0,90 | 1,00 |
| L2 | 0,995 | 0,96 / 0,14 | 1,00 / 1,00 / 1,00 | 0,004 / 0,85 | 0,90 | 0,99 |
| L3 | 0,59 | 0,62 / 0,47 | 0,25 / 0,52 / 0,35 | 0,36 / 0,53 | 0,10 | 0,12 |

**Corrélations exploratoires** (Spearman, 30 exécutions, avec TEST_STRUCT) :
| Mesure | ρ |
|---|---|
| compatibilité TREE ↔ unités (`sonde_unites_sur_TREE`) | **0,92** |
| identité multi-contextes (`cos_meme_mot`) | 0,75 |
| contamination par le voisin | −0,76 |

## 3. Lecture (directive §2)
- **Ce qui fait fonctionner TREE n'est pas le masque local, mais la nature des vecteurs qu'il reçoit.**
  - Avec les vecteurs d'unités E (locaux ou non), le réseau apprend des représentations quasi invariantes au contexte : cos même mot ≥ 0,97, contamination ≤ 0,03, toutes propriétés fonctionnelles décodables.
  - TREE(a, b) devient alors lisible par la **même** sonde que les unités : le résultat d'une composition est une unité du même espace, ce qui permet de la recomposer.
  - Avec les états contextualisés C, l'identité se dilue (cos synonymes ≈ cos autres), la contamination monte et le résultat de TREE n'est plus dans l'espace des unités : la composition n'est pas apprise.
- **Correction de lecture du pilote 1** : K1 (hiérarchie ≫ plat + TREE) ne s'explique pas par la localité imposée.
  - L1′ montre que des vecteurs d'unités calculés sur des états non locaux suffisent, dès lors qu'ils sont regroupés par segment et projetés dans l'espace conceptuel.
  - Le témoin plat T0 compose les **états de fin d'unité** du Transformer de jetons, qui restent contextualisés : c'est cette différence qui reste à isoler.
  - Le contrôle manquant est un plat + TREE sur des **moyennes de segment projetées**, sans attention conceptuelle. Il n'est pas lancé et serait à préenregistrer.
- **Noyau stable + composante contextuelle (§8)** :
  - L2 (local + projection contextuelle) fonctionne presque comme L0, avec une exécution dégradée : ajouter du contexte n'aide pas et peut nuire.
  - L3 (noyau S appris à partir de C par un objectif de stabilité de forme) **échoue** : le noyau ne devient pas stable (cos même mot 0,59) et ne porte pas la fonction (sonde 0,25).
  - Dans ce budget, un noyau fonctionnel stable n'est **pas appris** à partir de représentations contextualisées. Il est **obtenu** quand la représentation d'unité est calculée avant l'attention entre unités.
  - Le résultat soutient l'idée d'un noyau stable comme **entrée** de la composition, avec le contexte gardé à part. Il ne montre pas qu'un tel noyau peut émerger d'une représentation déjà contextualisée.

## 4. Limites
- Unités fournies, une tâche (composition affine), un générateur ; 4 000 maj.
- L3 dépend d'un choix d'objectif de stabilité (moyenne mobile par forme, poids 1) et de la dérivation de S depuis C. Son échec ne réfute pas toute forme de noyau appris.
- Les corrélations sont exploratoires : les bras diffèrent par construction.
- La compatibilité TREE ↔ HLevel (`legacyHLevel`) n'a pas été testée ici.

## 5. Suites proposées (non lancées)
1. Témoin plat + TREE sur moyennes de segment projetées (sépare le regroupement par unité de l'attention conceptuelle).
2. L3 avec S dérivé de E plutôt que de C (noyau appris sans contamination préalable), ou objectif de stabilité plus long.
3. Ajout du rôle de composition (position dans l'arbre) seulement après 1–2.
