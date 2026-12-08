# Pré-analyse des campagnes en cours (2026-12-07, ≈ 23 h 45)
Note **intermédiaire**, demandée par l'utilisateur, sur des résultats partiels.
- Aucun critère préenregistré n'est appliqué ici, aucun verdict n'est rendu, et rien ne modifie les analyses gelées : `hcmt/closure/analyse.py`, empreinte dans `hcmt/closure/freeze.txt`.
- Les rapports définitifs seront produits à la fin des campagnes.

## 1. CLOSURE/STAB — 4 exécutions sur 30 (monde 1, PC de Gabin)
| Exécution | TRAIN | VAL | TEST_STRUCT | composé (série du critère) | G / D | prof. 2 | unité réelle | constant | composé série E | PPV | décodab. | sonde pente |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D w1s2 | 1,00 | 1,00 | 0,99 | 0,996 (E) | 0,99 / 1,00 | 0,98 | 0,996 | 0,21 | 0,996 | 0,94 | 0,93 | 1,00 |
| DF w1s1 | 1,00 | 1,00 | 0,99 | 0,996 (E) | 1,00 / 0,99 | 1,00 | 1,00 | 0,21 | 0,996 | 0,96 | 0,93 | 1,00 |
| SE w1s2 | 0,99 | 1,00 | 0,935 | 0,978 (T) | 0,98 / 0,98 | 0,94 | 0,989 | 0,21 | 0,187 | 0,90 | 0,89 | 0,62 |
| SES w1s1 | 1,00 | 1,00 | 0,99 | 0,989 (T) | 0,98 / 1,00 | 0,98 | 0,996 | 0,21 | 0,223 | 1,00 | 1,00 | 0,47 |

Constats provisoires :
- **Les quatre exécutions s'entraînent.** SE est apprenable dans le monde 1 (TRAIN 0,99), alors qu'il ne l'était pas dans le monde 0 de développement (0,725).
- **Interchangeabilité élevée partout.** Un composé TREE issu d'un autre épisode remplace une unité réelle à 0,98–1,00, dans les deux arguments et à la profondeur 2. Le modèle constant est à 0,21.
- **Addendum A confirmé.** Pour SE et SES, la série E (injection en amont, mauvais espace) reste au niveau du modèle constant (0,19–0,22), alors que la série T atteint 0,98–0,99. La mesure d'origine aurait conclu à tort à une absence de fermeture.
- **Contrainte `fold`.** D est déjà au plafond (0,996), comme dans le pilote de développement. Le contraste DF − D sera probablement « plafond, non informatif » (règle préenregistrée).
- **Substituabilité corrigée** (`HcmtSubst`, R5). Synonymes et substitutions discriminantes « deux justes » sont à 0,975–1,00 dans les quatre exécutions, alors qu'un modèle constant obtient 0.
- **Décodabilité ≠ fonction, dans l'autre sens.** Dans SE/SES, la sonde linéaire de la pente tombe à 0,47–0,62, contre 1,00 pour D, alors que la composition fonctionne. Une propriété peut être utilisée sans être linéairement lisible.

**Réserve d'interprétation**, à porter au rapport sans modifier les critères :
- Pendant l'entraînement normal, TREE consomme déjà ses propres sorties aux nœuds internes de l'arbre équilibré. L'interchangeabilité **dans les arguments de TREE** est donc en grande partie induite par construction.
- Ce que la mesure ajoute réellement :
  - la réutilisation **hors contexte**, c'est-à-dire un composé d'un autre épisode ;
  - la réutilisation **à une position de feuille**.
- Pour D, la série E fait passer le composé aussi par les blocs conceptuels. Mais la réponse dépend surtout de TREE (C_last n'y entre qu'en résidu), si bien que la consommation **par l'attention conceptuelle** n'est pas isolée.
- Si le résultat se confirme, il faudra le formuler ainsi : « fermeture vis-à-vis de TREE, réutilisation hors contexte », et non « fermeture fonctionnelle générale ».
- Tester les autres consommateurs (attention, lecture associative, prédicteur, niveau supérieur) demande un instrument où ils déterminent la réponse.

## 2. JOINT étape 0 — 5 exécutions sur 8 démarrées (monde 0)
| Exécution | État | VAL |
|---|---|---|
| H5+local COMP | maîtrise : premier VAL ≥ 0,95 à **2 500** maj. | 1,00 à 3 500 |
| H5+local CTX | maîtrisé vers **1 000–1 500** maj. | 1,00 à 2 000 |
| H5+local ASSOC | lent : 1 000 maj. | 0,38 |
| T0 COMP | terminé, **non maîtrisé** (TRAIN 0,49 ; TEST_STRUCT 0,19 ; sans TREE −0,03) | 0,485, cohérent avec FLATCTL |
| T0 ASSOC | plateau : 3 000 maj. | 0,32 |

Pas encore lancées : T0 CTX, H5 ASSOC_COMP, T0 ASSOC_COMP.

**Coût.**

| | Nœuds par épisode | Paramètres actifs |
|---|---|---|
| H5+local | 1 287 | 225 008 |
| T0 | 366 | 187 208 |

Le témoin T0 est apparié à H3+local, pas à H5+local. Il faudra le signaler dans le rapport et dans le gel de J0.

**Prédiction conceptuelle.** Exactitude top-1 0,12–0,18 sur COMP, 0,34 sur CTX : toujours sans utilité visible.

Si ASSOC n'est pas maîtrisé à 6 000, il sera exclu des comparaisons J0–J5 (règle préenregistrée) et B_tot sera calculé sans lui.

## 3. MLC-S2 A4 — monde 1, 3 500 / 8 000 maj.
| Condition | S9 non apparié | Standard (2 démonstrations, sans aide), non apparié |
|---|---|---|
| M0 | 0,21 | identique à S9 (pas d'aide ; champ standard non imprimé pour X0) |
| X3 = X3D | 0,53 | **0,64** (erratum : la version initiale de cette note indiquait 0,48, valeur lue à 2 750 maj.) |
| X4 | 0,31 | **0,42** (erratum : 0,22 lu à 2 750 maj.) |

- X3 et X3D sont **identiques bit à bit** jusqu'ici, comme attendu : l'aide est identique jusqu'à 4 000 maj. C'est un contrôle technique satisfait.
- Le moment décisif est la décroissance de l'aide de X3D (4 000 → 5 000), suivie de 3 000 maj. sans aide. On saura alors si le circuit se conserve (C-X3D).
- La sonde « effets@fonction » reste basse (≈ 0,25) : la représentation des conséquences n'est pas encore lisible.

## Erratum (2026-12-08, 0 h)
- Pour X3/X3D et X4, la colonne « standard sans aide » de la version initiale reprenait les valeurs à 2 750 maj. (0,48 et 0,22). Les valeurs à 3 500 maj. sont 0,643 et 0,417.
- La lecture qualitative est inchangée, et aucune décision n'en a dépendu.
