# Audit de validité du benchmark COG (modalité clic `cogc-NN-I`)

Lecture seule de `scripts/cog_gen.py` (plan() l.608-666, cadapt l.1106, make_clevel l.1156, classes C* l.798-1105) et de `COG_SPEC.md`. Aucune exécution lourde (5 lectures de `COG_ORACLE` sur des env. isolés pour confirmer des `opt`).

## 1. Constat structurel (valable pour toutes les tâches)

1. **Une seule interface, un seul geste** : cliquer un objet, ressentir un changement visuel, finir par cliquer le but. Les 8 familles sont des variantes de « cliquer A change l'état de B ». Les tâches se distinguent surtout par les *paramètres* de `plan()` (attribut, `conflict/agree`, skin, rotation, décors, nb de niveaux), pas par des mécanismes différents.
2. **Aucune pénalité d'un clic erroné**, hors BUDGET : limite de pas `max(120, 8*opt+40)` (l.~1190) pour `opt` observé 4..13, alors que la grille n'a que 42 cases et ≤ 10 objets. Un balayage exhaustif ne peut donc jamais faire échouer un niveau : le taux de réussite est saturé, seule l'efficacité `opt/clics` discrimine.
3. **KEY ne requiert pas l'appariement** : `CKey.click` (l.~826) garde `picked` (les clés ne sont pas consommées) et une porte s'ouvre si *une* clé appariée a été prise. Cliquer toutes les clés puis toutes les portes ouvre tout, quel que soit l'attribut (couleur/forme), `conflict`, `agree` ou `shift`. Les leurres de `cpair` (l.786) sont donc inoffensifs. Borne d'une stratégie sans mémoire ni concept (balayer tous les objets, puis rebalayer ceux qui n'ont pas répondu) : `N + (p+1)` clics contre `opt = 2p+1`, soit une efficacité >= ~0,6 sans aucun concept.
4. **SWITCH ne requiert pas non plus l'appariement** : les ponts ne sont jamais cliqués dans la solution (`opt = p+1`), `omask` (l.~857) est une permutation, donc presser tous les interrupteurs ouvre tous les ponts. `shift` et attribut sont sans effet.
5. **« Chaîne de profondeur 2 »** (KEY,KEY / SWITCH,SWITCH / KEY,SWITCH) : en clic, ce sont deux modules *indépendants* juxtaposés (aucune dépendance causale, rien n'est caché derrière la première porte). Ce n'est qu'un doublement du balayage.
6. **Fuites** : (a) le rôle est porté par la taille (grand/petit) au sein de chaque module (`cpair`, `big_actor`) ; le côté « grand » est retiré par niveau, mais la dichotomie à deux classes de taille est constante. (b) `on/off/acc/bar` gardent leur sens durant l'épisode, même avec le skin `full` (l.85 conserve on/off/bar) ; de plus les carrés de progression (`render`) affichent `on` et `off` dans *chaque* image. (c) la case but est la seule non appariée (tous les autres objets d'un module vont par paires d'attribut). (d) COUNT : plaques = seuls petits anneaux/carrés, jeton EXCH = seul grand anneau. (e) la spec dit « couleur du but fixe par épisode » mais `level_style` (l.83) la retire à chaque niveau i>0 : écart spec/code, sans gravité.
7. **Échantillon de test minuscule** : 3 env. par tâche (indices 9-11), `idx%2` donne 2 env. d'une famille et 1 de l'autre ; pas de variance estimable par famille.
8. **Nouveauté val/test** : les familles EXCH/ORDER (val), CARRY/COUNT (test) sont de vraies familles nouvelles ; mais plusieurs tâches de la liste val/test ne sont que des recombinaisons des familles dev (chaînes de KEY/SWITCH, SWITCH en val de la tâche 5, KEY,SWITCH en test de 13/14/16).
9. **Défaut de code, tâche 07** : (i) `CGoalItems` (l.1084), mode `minority` : les objets requis (`need=1`) sont toujours 4 de `cols[1]`, les non requis 3 ou 4 de `cols[0]`. Le « minoritaire » est en fait la majorité (ou une égalité) : contraire à la spec et à la version avatar (2 requis vs 3-4). (ii) avec COUNT (test), le but est `CGoalItems` et non `CGoalClick` ; `CCount.done` est `True` par défaut (l.807/1029) : le COUNT est une décoration sans effet sur la solution (`opt` = 4-5, confirmé : `cogc-07-9` -> [4,5,4,4,5]). (iii) aucun coût à cliquer un objet inutile : tout cliquer (7-8) résout.
10. **COUNT** : `inv=1` est équivalent à `inv=0` (porte ouverte ssi nb allumées = `kneed` dans les deux cas ; seul le nombre de pips affiché change). La porte est un prédicat visible en direct : monter une plaque à la fois jusqu'à ouverture donne `opt` sans concept.
11. **BUDGET seul** (tâches 3 niveau B, 9/12 dev) : but `all` (l.~1167) avec 4-5 objets, jauge `opt+3` (`opt0<8`), jamais de ravitaillement : cliquer chaque objet une fois est optimal. Aucun concept requis (`cogc-12-0` : opt 5,5,5,4,4... ; `cogc-09-0` : 5,4,5,5,4).

## 2. Tableau COG-01..16 (clic)

Famille/plan : `plan()` ; « sans concept » = balayage sans mémoire avec retour visuel.

| Tâche | Mécanismes (dev / val / test) | Capacité nécessaire ? Coût sans concept vs avec | Verdict |
|---|---|---|---|
| 01 | KEY/SWITCH ; KEY,KEY/EXCH ; COUNT/SWITCH,SWITCH ; niveaux p=[1,1,2,2,2] (opt 5,5,7,7,7) | Dev : appariement non requis (pt 3-4) ; N+(p+1) vs 2p+1. EXCH : réellement à découvrir. COUNT : montée jusqu'à ouverture. | partiellement valide (valide seulement EXCH ; dev/COUNT/chaînes = superficiel) |
| 02 | idem 01, skin `full` + rotations (l.617) | Rien ne réapparaît transformé : les couleurs/formes sont déjà redistribuées dès le niveau 1 (skin `objects`). Ni objet persistant à reconnaître. Seul changement : fond + rotation, `on/off` conservés. | variante superficielle de 01 |
| 03 | A seul, B seul, A+B (niveaux 3-5) : modules additifs sans couplage ; KEY+BUDGET : opt composé 7 < 8 donc jauge `opt+3` non contraignante ; PAIR+BUDGET : seul vrai couplage (clics ratés coûtent) | Composition = somme d'objectifs indépendants ; pas d'interaction entre concepts, sauf PAIR+BUDGET. | partiellement valide (test PAIR+BUDGET seul) |
| 04 | KEY/SWITCH ; EXCH ; CARRY ; paires 2,3,3,3,3 | KEY/SWITCH : prédire une paire inédite inutile (pt 3-4). EXCH/CARRY : la règle d'attribut apprise sur la 1re paire prédit les suivantes ; un essai-erreur coûte ~p²/2 clics au lieu de 2p. | partiellement valide (val/test seulement) |
| 05 | KEY ; SWITCH ; CARRY + BUDGET serré (slack 3), `conflict` | KEY dev : faire « tout petits, puis tout grands, puis but » coûte exactement `opt` ; ordre inversé = +3 = slack : la bonne expérience (couleur vs forme) n'est pas requise. SWITCH val : seul le rôle par taille est à deviner (50 %), pas l'attribut. CARRY test : l'expérience discriminante est utile. | variante superficielle (dev, val) ; valide en test CARRY |
| 06 | dev KEY/SWITCH : attribut échangé après niv. 2 ; val ORDER asc->desc, EXCH shift 0->1 ; test CARRY attr échangé, COUNT inv | Dev : la révision n'a aucune conséquence (pt 3-4), la contradiction est inobservable. ORDER/EXCH/CARRY : vraie révision (reset d'ordre, mauvais conteneur). COUNT : même règle réelle (pt 10), seul le sens des pips change. | partiellement valide (val/test hors COUNT) |
| 07 | dev `all` (reach impossible) ; val `minority` ; test `all/minority` + COUNT | Aucune pénalité : tout cliquer (7-8 clics) vs 4 ; le but n'est jamais requis par un échec. Minoritaire = majorité (pt 9). COUNT inerte. Aucun lien clé->porte. | variante superficielle / non mesurant (défaut de code) |
| 08 | `ENAB+NOVEL[idx%4]` ; niveaux 4-5 skin `full` + rotation + `vert=flip` | `vert` n'a aucun effet en clic (pas de pièces) ; le skin change déjà à chaque niveau ; `on/off` conservés. Transfert = même mécanisme, mêmes dessins redistribués. | variante superficielle |
| 09 | dev BUDGET/PAIR ; val EXCH/ORDER ; test CARRY/COUNT | ORDER (carré de l'aire visible, reset sur faute : coût ~n²/2 vs n), EXCH, CARRY : vrais mécanismes à découvrir. BUDGET : trivial (pt 11). COUNT : montée sans concept. PAIR : valide (opt 4 vs ~6-8). | valide (val/test hors COUNT) ; BUDGET invalide |
| 10 | dev KEY/SWITCH ; val EXCH ; test COUNT ; décors `effect` et `echo` | Cliquer un décor ne coûte qu'un clic, ne modifie rien : le décor est sans conséquence, 1-2 clics sur 7. L'attribution causale n'est jamais forcée (rien n'est « tenté »), pas de corrélation prédictive avant l'effet. Le décor `effect` est un hybride de porte (couleur de la clé 0, forme de la porte). | variante superficielle |
| 11 | surfaces KEY/SWITCH/chaîne ; +EXCH ; +COUNT, la famille change à chaque niveau | Seule tâche où la famille varie *dans* l'épisode : l'invariant « agir sur A, puis but quand tout est ouvert » est transférable. Pas de hiérarchie réelle (pas de concept de niveau supérieur formé à partir de sous-concepts). | partiellement valide |
| 12 | NOVEL[idx%2] sur 10 niveaux de taille constante | `opt` 4-5 : plafond. BUDGET/COUNT : rien à apprendre ; PAIR/ORDER/CARRY/EXCH : gain possible mais petit (~2x). Attribut constant dans l'épisode : seul PAIR/ORDER montrent une pente. | partiellement valide (faible dynamique) |
| 13 | KEY/SWITCH ; chaînes ; CARRY/KEY,SWITCH, `conflict`, `shift` (anti) | Leurre et « anti » invisibles pour KEY/SWITCH (pt 3-4) : l'agent naïf n'est pas piégé. CARRY seulement : le mauvais appariement coûte 1 clic par essai. | variante superficielle (hors CARRY) |
| 14 | `agree` niv. 1-2, `conflict` niv. 3-5 | Hors CARRY, l'ambiguïté n'a pas de conséquence. CARRY : un agent qui s'est engagé sur la mauvaise hypothèse paie des essais, mais le coût reste ~p clics. | variante superficielle (hors CARRY) |
| 15 | KEY/SWITCH `any` : 2-3 clés, 3 portes, 2 hybrides inertes | Reconnaissance par l'effet réelle : une clé suffit (toute clé ouvre les 3 portes), les hybrides ne répondent pas, coût sans concept N=8 clics vs 5. SWITCH `any` : les 3 interrupteurs sont tous nécessaires (pas d'équivalence). | partiellement valide (KEY) |
| 16 | KEY/SWITCH ; chaînes ; CARRY/KEY,SWITCH ; niv. 4-5 « anti » | Pour KEY/SWITCH, aucun transfert négatif possible (pt 3-4) : l'ancien concept n'est pas faux. CARRY seulement. | variante superficielle (hors CARRY) |

## 3. Influence d'un schéma « l'objet de rôle A doit être cliqué avant que B réponde »

- **Peut influencer** (gain d'efficacité, au plus p+1 clics sur N, car l'ordre seul évite les clics de porte prématurés) : KEY (01, 02, 04, 05, 06 dev, 08, 10, 13, 14, 15, 16, 11, 03 si KEY), SWITCH (« action à distance », sans appariement), EXCH (pad avant porte), CARRY (objet avant conteneur), COUNT (plaques avant porte, mais le retour visuel suffit). Les gains les plus nets sont pour CARRY/EXCH.
- **Ne peut pas influencer** : tâche 07 (aucun module activateur dans les trois splits ; COUNT inerte) ; BUDGET et PAIR (symétrique, pas de rôles) et ORDER (rôles identiques, ordre sur une magnitude) donc 09 dev, 09 val ORDER, 12 pour ces familles, 03 niveaux B ; les volets « inversion d'attribut » de 06/13/14/16 sur KEY/SWITCH (la relation d'appariement y est sans effet, seule la précédence compte et elle ne change jamais).
- Conséquence : sur ces tâches/familles une différence de résultat entre un agent avec et sans schéma de clic ne peut venir que du bruit ou de l'ordre de balayage.

## 4. Facteurs de confusion à reporter

1. Pas de pénalité d'erreur : le taux de réussite est saturé ; seule l'efficacité compte.
2. Appariement non requis (KEY persistant, SWITCH permutation).
3. Rôle donné par la taille, convention `on/off/acc` stable, carrés de progression.
4. « Chaînes » = juxtaposition indépendante.
5. COUNT : `inv` équivalent, hill-climbing, inerte en 07.
6. 07 : « minority » défectueux, `need` toujours 4.
7. BUDGET seul trivial ; PAIR+BUDGET seul vrai couplage.
8. n=3 env. de test par tâche, 2 familles par split.
9. Nouveauté val/test mélangée à des recombinaisons de familles dev.
10. Écart spec/code sur la couleur du but ; `vert` sans effet.

## 5. Changements minimaux pour rendre valides les tâches faibles (sans toucher aux données déjà évaluées)

Implémentation : nouvelle version du générateur (paramètre `ver=2` entrant dans les graines et préfixe d'id distinct, p. ex. `cogd-`) ; `cogc-*` reste figé.

1. **KEY** : clé consommée à l'ouverture ou main à un seul emplacement (clé active remplacée à chaque clic de clé) : l'appariement devient requis ; les leurres `conflict/anti` ont alors un coût (les tâches 01, 02, 04, 05, 06, 08, 13, 14, 16 en dépendent).
2. **SWITCH** : ponts exclusifs ou à usage unique (presser un second interrupteur referme le pont précédent) et pont à cliquer : l'appariement devient nécessaire.
3. **Pénalité d'erreur** : un clic de porte sans clé, ou de mauvais conteneur, remet à zéro les clés prises ; limite de pas resserrée (`3*opt+10`) ; ou petite jauge globale.
4. **Chaînes réelles** : la clé 2 (ou le plateau) n'apparaît ou n'est cliquable qu'après l'ouverture de la porte 1.
5. **07** : corriger `minority` (`need` = couleur à 2-3 éléments, l'autre 4-5), lier COUNT au but (`goal=reach` avec `CGoalClick`), faire d'un clic sur objet non requis une erreur (reset de niveau) pour que le but soit déductible ; ajouter une vérification de `opt < nb objets`.
6. **10** : un clic sur un décor ferme ou réinitialise le mécanisme réel (intervenir coûte), et `echo` précède la cause d'un pas au lieu de la suivre ; ou jauge serrée.
7. **02/08** : réapparition de *mêmes* identités (forme-gabarit des clés/portes) transformées (rotation, recoloration) entre niveaux, avec attribut « forme à rotation près » ; `on/off` redessinés avec le skin `full`.
8. **03** : forcer `opt0 >= 8` pour que le ravitaillement de BUDGET soit nécessaire, et coupler (la porte B n'est accessible qu'après A).
9. **12** : retirer BUDGET/COUNT du menu dev ; allonger ORDER (n=5-6) / CARRY (p=3) pour un plafond d'efficacité plus large (opt 8-12).
10. **06 COUNT** : changer réellement le nombre requis (par exemple `k` -> `np-k` de plaques allumées), pas seulement les pips.
11. **Rapport** : publier systématiquement le balayage sans mémoire (N+(p+1)) comme ligne de base, et rapporter dev/val/test par famille.

Les conclusions sur 09 et 15 (KEY) et sur les familles ORDER/EXCH/CARRY sont les plus solides ; 02, 07, 08, 10, 13, 14, 16 (hors CARRY) ne mesurent pas la capacité annoncée dans l'état actuel.
