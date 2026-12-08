# PRÉENREGISTREMENT V21 — HCMT CLOSURE/STAB : fermeture fonctionnelle de TREE et noyau conceptuel stable (2026-12-07, nuit)
Rédigé **avant** la lecture du pilote de développement et avant toute exécution sur les mondes 1–3. Directive « Fermeture fonctionnelle… », §3–§4 (priorité 2).

**Statut : exploratoire.** Aucune partition réservée n'est utilisée.

Pilote de développement (monde 0, graine 1, bras D, DF, SE, SES ; `hcmt/closuredev/`) :
- il sert **uniquement** à vérifier l'évaluabilité des mesures (ni plancher ni plafond) et l'absence d'erreur d'exécution ;
- il ne sert à fixer aucun seuil, et aucun seuil ci-dessous ne sera modifié après sa lecture ;
- s'il révèle un défaut d'instrument, un addendum déclaré sera rédigé avant le lancement.

## 1. Questions
1. **Fermeture fonctionnelle.** Une sortie de TREE, c = TREE(a, b), est-elle une **unité fonctionnelle**, c'est-à-dire interchangeable avec une unité réelle de même fonction h = g∘f lorsqu'elle est consommée par le niveau conceptuel (attention conceptuelle **et** TREE), dans l'un ou l'autre argument de TREE, et hors de son contexte d'origine ? Ou est-elle seulement **décodable** ?
2. **Contrainte de fermeture.** Une contrainte autonome améliore-t-elle cette fermeture ? Avec la contrainte « fold », deux unités adjacentes sont remplacées pendant l'entraînement par leur composé TREE, consommé comme une unité. La réponse attendue est inchangée par associativité, et **aucune identité de composé n'est fournie**.
3. **Noyau stable.** Un noyau S appris **depuis les unités** (E), complété d'une composante contextuelle K issue de C, conserve-t-il la composition ? Change-t-il l'identité, la stabilité, la substituabilité et la sensibilité fonctionnelle des représentations ? Rappel : REP-LOC a montré que le noyau appris **depuis C** échoue (L3).

## 2. Bras
Pour tous les bras : COMP, unités PROVIDED (privilégiées, identiques pour tous), sans prédiction conceptuelle, 4 000 maj., lot 16, lr 1e-3, évaluation toutes les 500.

| Bras | Spéc. | Description |
|---|---|---|
| D | `H3+local+nocpt` | référence : pilote 1 D, FLATCTL D |
| DF | `H3+local+nocpt+fold` | D + contrainte de fermeture, p = 0,5 par épisode d'entraînement ; paramètres identiques |
| SE | `H3+local+nocpt+tSE` | entrée de TREE = lnc(skOut([S ; K])), avec S = lnc(sHead(Ev)) (noyau depuis les unités) et K = kHead(C) (composante contextuelle) ; capacité appariée à D (dff réduit) |
| SES | `H3+local+nocpt+tSE+stab` | SE + objectif de stabilité de S : moyenne mobile détachée des S passés de la même forme observable, poids 1 |

| DS (secondaire) | `H3+local+nocpt+selfc` | D sans attention entre unités : bras C de FLATCTL |

**DS est ajouté après lecture des résultats FLATCTL** (D = C) et **avant** lecture du pilote de développement CLOSURE et tout gel. Raison : FLATCTL montre que l'attention conceptuelle n'est pas nécessaire à la composition. DS permet de vérifier si la fermeture dépend de cette attention. DS − D est rapporté, sans critère de soutien.

Mondes 1–3 × graines 1–2, soit **30 exécutions**.

Diagnostics : `-Dhcmt.closure=true -Dhcmt.repdiag=true -Dhcmt.subst2=true -Dhcmt.cost=true`.

Contrôles techniques : `hcmt/selftest-hcmt-closure.txt` (21/21) :
- oracle cohérent avec le monde ;
- auto-transplantation à effet nul exact ;
- modèle constant ≤ fréquence majoritaire, et 0 sur la substitution discriminante ;
- fold : J−1 unités dans environ 50 % des passes d'entraînement, jamais à l'évaluation, gradient vers TREE ;
- SE : S indépendant des unités suivantes, gradient de stabilité vers sHead seulement.

## 3. Mesures de fermeture (`HcmtClosure`, 400 épisodes VAL COMP par exécution)
- Dans l'épisode receveur, la ligne E_k d'un **mot** est remplacée par un vecteur V. La réponse attendue est celle de l'oracle symbolique avec f_k := h(V).
- On ne compte que les substitutions **discriminantes** (réponse attendue ≠ réponse d'origine) : un modèle qui ignore V obtient 0.

| Mesure | V |
|---|---|
| `unite_reelle` | E moyen d'un mot réel de fonction h (plafond de transplantation) |
| `compose` | TREE(a, b) d'une paire de mots d'un **autre** épisode (réutilisation hors contexte) |
| `compose_prof2` | TREE(TREE(a, b), c) |
| `compose` gauche / droite | selon que la feuille k est l'argument gauche ou droit au dernier embranchement de l'arbre équilibré |
| `aleatoire` | vecteur aléatoire de même norme (réponse inchangée rapportée) |
| `modele_constant_max` | fréquence de la classe majoritaire des réponses attendues |
| `recuperation_ppv` | plus proche voisin du composé dans le lexique des entrées de TREE → fonction h ? |
| `decodabilite` | sonde linéaire de fonction entraînée sur les unités, appliquée aux composés |

D'autres consommateurs ne sont pas évaluables ici et ne seront revendiqués d'aucune façon :
- le prédicteur conceptuel : aucun bras n'en a ;
- le niveau supérieur : un seul niveau ;
- la lecture associative REL : H5 n'est pas utilisé.

## 4. Critères (fixés avant observation)
**Fermeture fonctionnelle dans une exécution** : TRAIN/COMP ≥ 0,90 **et** les trois conditions suivantes :
- `compose` ≥ 0,80 ;
- `compose` ≥ `unite_reelle` − 0,10 ;
- `compose` ≥ `modele_constant_max` + 0,30.

Un bras **satisfait** la fermeture dans ≥ 5/6 exécutions. Les deux arguments sont exigés : gauche **et** droite ≥ 0,70 en moyenne sur le bras. La profondeur 2 (`compose_prof2`, mêmes seuils) est secondaire.

**Décodable sans être interchangeable** dans une exécution : `decodabilite` ≥ 0,80 et `compose` < 0,50. Rapporté.

**Effet de la contrainte** (DF − D, apparié, n = 6) :
- soutenu si l'écart moyen de `compose` est ≥ +0,10 avec ≥ 5/6 paires positives ;
- coût déclaré si VAL ou TEST_STRUCT baisse de plus de 0,03 en moyenne ;
- si D satisfait déjà `compose` ≥ 0,90 dans ≥ 5/6 exécutions : « plafond, contraste non informatif ».

**Noyau stable** (SE − D et SES − SE, appariés, n = 6) :
- évaluable si le bras est évaluable dans ≥ 4/6 exécutions (TRAIN ≥ 0,90) ;
- sur VAL et TEST_STRUCT : soutenu si moyenne ≥ +0,10 et ≥ 5/6 paires positives ; « pas de différence détectée » si |moyenne| ≤ 0,03 ;
- les mesures de représentation sont rapportées sans critère : cos même mot, synonymes, autres, contamination, sondes de fonction/pente/décalage, substitution corrigée.

**Confirmation indépendante de la corrélation exploratoire de REP-LOC** (ρ = 0,92 entre `sonde_unites_sur_TREE` et TEST_STRUCT) :
- sur les 30 exécutions : Spearman ρ entre `sonde_unites_sur_TREE` et TEST_STRUCT/COMP, et entre `compose` et TEST_STRUCT/COMP ;
- **confirmée** si ρ ≥ 0,50 avec p < 0,05 (permutation, 10 000) ;
- **non évaluable** si l'écart-type de TEST_STRUCT entre exécutions est < 0,05 (plafond) ;
- la corrélation n'est jamais lue comme une causalité.

Pas de nouveau bras ni de seuil modifié après observation sans addendum déclaré.

## 5. Exécution
- Classes : `/tmp/icl-rel80` (local) et `C:\gw01run\tmp\icl-rel80r` (rel79 + crochet `hcmt.subst2` ; D reproduit le pilote 1 bit à bit à 500 maj.) (PC de Gabin, ≤ 4 processus, BelowNormal) ; empreintes dans `hcmt/closure/freeze.txt` au lancement.
- Journaux : `hcmt/closure/<bras>_w<m>_s<g>.log`.
- Rapport : `REPORT_V21_HCMT_CLOSURE.md`.

## Addendum A (2026-12-07, 23 h 30) — avant tout lancement sur les mondes 1–3
Rédigé **après** lecture du pilote de développement (monde 0, `hcmt/closuredev/remote/dev_*.log`) et **avant** toute exécution confirmatoire. Aucun seuil n'est modifié. Aucune mesure de la nouvelle série n'a été faite sur le pilote.

**Défaut d'instrument constaté.**
- Pour `treeIn=SE`, la sortie de TREE vit dans l'espace d'entrée de TREE, T = lnc(skOut([S ; K])).
- Or `HcmtClosure` injectait le composé à la ligne E du niveau, en amont de sHead, des blocs conceptuels et de kHead. La mesure `compose` des bras SE/SES confondait donc deux espaces.
- Elle n'est pas une mesure de fermeture : dans le pilote, `compose` vaut 0,14–0,17, au niveau du modèle constant (0,18), alors que `unite_reelle` vaut 0,95 pour SES.
- Pour D, DF et DS, l'entrée de TREE est lnc(E), et l'injection en E reste cohérente.

**Correction.**
- Nouvelle intervention `Interv.ovTIdx/ovTRow` : remplacement d'une ligne de l'**entrée de TREE**. Elle est inactive par défaut (D reproduit le pilote 1 bit à bit).
- Nouvelle série `entree_TREE: unite_reelle_T, compose_T, compose_prof2_T, aleatoire_T`, calculée avec les mêmes receveurs, donneurs et mots que la série E.
- `unite_reelle_T` utilise la moyenne de l'entrée de TREE du mot (lexique T).
- Tests : auto-injection à effet nul exact pour E et SE (82 injections chacun), série rapportée (`selftest-hcmt-closure.txt`, 24/24).

**Règles.**
- Bras D, DF, DS : le critère de fermeture reste celui du §4, sur la série E, où le composé est consommé par le niveau entier : attention conceptuelle **et** TREE. La série T est rapportée.
- Bras SE, SES : le critère du §4 (mêmes seuils, mêmes conditions gauche/droite et TRAIN) s'applique à la série T : `compose_T`, `unite_reelle_T`, modèle constant.
  - La série E y est rapportée comme non interprétable.
  - Pour ces bras, la fermeture ne peut concerner que la consommation **par TREE** : le composé n'a pas de représentation dans l'espace des unités. C'est une limite de l'architecture SE, déclarée.
- Comparaison entre architectures : seule la série T est commune à tous les bras. `compose_T` (SE − D) est rapporté sans critère.

**Autres constats du pilote de développement** (une exécution, rapportés à titre indicatif, sans conséquence sur les règles) :

| Bras | TRAIN | `compose` (série E) |
|---|---|---|
| D | 1,00 | 0,997 |
| DF | 0,995 | 0,987 |
| SE | 0,725 (non évaluable à 4 000 maj. dans le monde 0) | — |
| SES | 0,965 | — |

- La règle de plafond du §4 (contraste DF − D non informatif si D ≥ 0,90 dans ≥ 5/6) est maintenue telle quelle.

**Classes** : `/tmp/icl-rel81` (local) et `C:\gw01run\tmp\icl-rel81r` (PC de Gabin). Elles remplacent rel80, qui n'a été lancé nulle part.
