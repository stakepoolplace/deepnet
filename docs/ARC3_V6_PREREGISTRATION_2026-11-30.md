# Préenregistrement — ARC-AGI-3 v6 : inférence active du but, modèle d'effets causal, planification en boucle fermée (30 novembre 2026)

Rédigé **avant** l'écriture du code v6 et avant toute partie v6. Les résultats seront publiés même si les hypothèses sont
réfutées. Répertoire : `experiments/benchmarks/arc3-v6-20261130/`. Références :
- v3 (`rcrn`) ;
- v5 (`experiments/benchmarks/arc3-v5-20261130`, toutes les hypothèses réfutées sauf H4a sur les jeux générés).

## Diagnostic qui motive v6 (jeux de développement uniquement)

Ces constats viennent :
- des 12 jeux réels de développement de v4 (ar25 bp35 dc22 ft09 g50t ka59 lp85 ls20 r11l sc25 sp80 vc33), dont les trames ont
  déjà été examinées en v4 ;
- des compteurs des parties v5 déjà publiées.

1. **Plantage** : la poussée récursive du modèle d'effets relatif (`ObjectModel.tryMove`) n'a pas de garde. Elle provoque un
   `StackOverflowError` sur ar25, et aussi sur lf52 et cn04 (seule la ligne d'erreur a été lue). Les 23 parties v5 « manquantes »
   étaient ces plantages.
2. **Les plans en imagination sont presque toujours démentis** sur les jeux réels : ls20 626/655, sp80 827/880, dc22 461/506,
   ar25 133/135. Le modèle relatif, juste à 92 % sur les jeux générés, ne l'est qu'à 5 % (ar25), 14 % (ka59) et 51 % (ls20).
   Les erreurs observées (`ARC_ODEBUG`) relèvent de trois causes :
   - un objet fait de plusieurs couleurs n'est pas un seul corps : une partie bloque l'autre ;
   - la couleur révélée derrière un objet qui se déplace est une moyenne, et non ce qui avait été vu à cet endroit ;
   - un seul objet d'une couleur bouge (l'objet sélectionné, marqué par une couleur intérieure) et le modèle ne sait pas lequel.
3. **Les compteurs ne sont pas en cause** : hors du masque de barre d'état, aucune région ne change à la majorité des pas.
4. **Le niveau 1 se gagne par une exploration aveugle.** L'inférence d'intention n'agit qu'après une victoire. Dans ka59 (0 niveau
   pour tous les agents), le but est pourtant exprimable par la grammaire (une pièce à l'intérieur d'un cadre creux).
5. **Le métacontrôle par la surprise s'est trompé** (v5 H4b) : sans lui, v5 faisait mieux sur les jeux générés de test.

## Architecture v6 (sur la base de v5 ; chaque mécanisme s'applique à plusieurs niveaux d'abstraction)

### M1 — Inférence active du but : tester les hypothèses dans l'ordre optimal de recherche

Bases :
- test d'hypothèses par le cortex préfrontal (Collins & Koechlin, 2012) ;
- exploration par buts auto-générés (IMGEP : Forestier, Portelas, Mollard & Oudeyer, 2022) ;
- recherche séquentielle optimale (règle de l'indice p/c ; Weitzman, 1979, « Pandora's box »).

À tout moment, **avant comme après la première victoire**, l'hypothèse poursuivie est celle qui maximise
**p(h) / c(h)** :
- p(h) est la probabilité a posteriori de la grammaire de v5 : a priori d'Occam, preuves des victoires, réfutations ;
- c(h) est le coût estimé de son test : la longueur du plan imaginé qui la satisfait. On ne la calcule que pour les M hypothèses
  les plus probables qui sont **contrôlables**, c'est-à-dire dont la violation a déjà changé sous l'effet d'une action du niveau.

Une hypothèse atteinte sans victoire est réfutée. Cette règle remplace l'échantillonnage de Thompson de v5. Elle s'applique au
niveau 1, où v5 explorait à l'aveugle, comme aux niveaux suivants.

### M2 — Modèle d'effets causal (perception de l'objet et causalité, Spelke ; copie d'efférence)

Bases :
- principes de cohésion et de destin commun (Spelke, 1990) ;
- permanence et occlusion (Baillargeon, 1987) ;
- causes latentes (Gershman & Niv, 2012).

- **Corps par destin commun** : des segments qui se touchent et se déplacent ensemble forment un corps. La règle est apprise et
  évaluée par ses prédictions, comme les autres.
- **Mouvement conditionnel** : quand seuls certains objets d'une couleur bougent, l'attribut qui les distingue (une couleur
  contenue) est appris comme condition, ce qui revient à séparer les causes latentes.
- **Mémoire du fond** : la couleur révélée derrière un objet qui part est la dernière couleur vue à cet endroit (permanence).
- **Franchissement** appris par couple (couleur qui bouge, couleur de l'obstacle), avec repli global.
- **Garde de récursion** de la poussée.

### M3 — Planification en boucle fermée sur un graphe mixte

Bases :
- planification par modèle et expérience mêlés (Dyna : Sutton, 1990) ;
- commande prédictive ;
- balayages vers l'avant de l'hippocampe (Pfeiffer & Foster, 2013).

- L'imagination suit les **transitions réellement observées** quand elles existent, et le modèle seulement ailleurs.
- La précision de chaque modèle est suivie par type d'action (simple, clic) pour choisir le prédicteur.
- **Au premier démenti, l'agent apprend puis replanifie aussitôt** depuis l'état réel, au plus 3 fois de suite, au lieu
  d'abandonner le plan et d'attendre 8 actions comme en v5.

### M4 — Rationalité limitée et stratégie mixte (Lieder & Griffiths, 2020 ; théorie des jeux)

- Budgets déterministes : prédictions par appel d'imagination et par niveau, valeur de l'information limitée à un échantillon
  d'actions candidates.
- **Stratégie d'exploration** : sans signal de récompense fiable avant la victoire, le choix minimax contre une nature inconnue
  est une stratégie mixte uniforme entre les deux styles de clic (aléatoire, comme v3 ; central, comme v4). EXP3 avec la surprise
  est retiré.
- Le développement peut retenir l'un des deux styles purs si les jeux de développement (générés **et** réels) le justifient. Ce
  choix sera déclaré dans l'addendum de figement.

Contraintes maintenues :
- moteur jamais cloné ni interrogé ;
- clics à coordonnées entières ;
- ACTION7 seulement comme annulation vérifiée ;
- aucune règle propre à un jeu ou à une famille.

La grammaire de buts de v5 n'est pas étendue.

## Partition

- **Développement** :
  - jeux générés `dev-000` à `dev-059` ;
  - les 12 jeux réels de développement de v4 (examen des trames autorisé), graines quelconques.
- **Test principal** : les **13 jeux réels tenus à l'écart en v4** (cd82 cn04 lf52 m0r0 re86 s5i5 sb26 sk48 su15 tn36 tr87 tu93
  wa30), graines 4–13. Ce sont les mêmes graines que l'évaluation v5 : les parties v3 et v5 existantes servent de référence
  appariée.
  - Contamination déclarée : nombres de niveaux de v1–v5 ; compteurs v4 de tn36, cn04, lf52, su15 et cd82 ; ligne d'erreur v5 de
    lf52 et cn04.
  - Aucune trame de ces jeux n'a été examinée, et aucune ne le sera avant l'évaluation.
- **Test secondaire** : les 56 jeux générés de test de v5, graines 1–3. Ils ont été joués une fois et leurs résultats agrégés sont
  connus ; aucun développement ne les utilisera.

## Conditions de l'évaluation (figées)

| Mode | Description | Jeux réels tenus à l'écart | Jeux générés de test |
|---|---|---|---|
| `v6` | architecture complète | graines 4–13 | graines 1–3 |
| `v6-noactive` | sans M1 : hypothèse poursuivie seulement si crédible, par Thompson (v5) | graines 4–8 | graines 1–3 |
| `v6-v5model` | sans M2 : modèle d'effets de v5, garde de récursion comprise | graines 4–8 | graines 1–3 |
| `v6-noreplan` | sans M3 : planification de v5 (boucle ouverte, attente après démenti, modèle seul) | graines 4–8 | graines 1–3 |
| `v6-nonet` | sans réseau RCRN | graines 4–8 | graines 1–3 |

- Références : `rcrn` et `v5`, dont les résultats existent déjà avec les mêmes graines.
- 2 000 actions par partie, délai de 1 800 s. Une partie en erreur ou hors délai compte pour 0 niveau.
- Aucune variable `ARC_*` n'est définie.
- Exécution : jeux générés d'abord, puis jeux réels, sans calcul simultané.

## Hypothèses (seuils non modifiables ; « niveaux » = somme sur les jeux, moyenne sur les graines)

- **H1 (principale)** : sur les 13 jeux réels tenus à l'écart, `v6` réussit au moins 1,25 fois les niveaux de `rcrn` (9,5 → seuil
  11,9). La borne basse de l'IC 95 % bootstrap apparié (sur les jeux) de `v6` − `rcrn` doit être > 0.
- **H2** : sur les mêmes jeux, `v6` réussit au moins 1,25 fois les niveaux de `v5` (7,3 → seuil 9,1), avec IC 95 % > 0.
- **H3 (au-delà du niveau 1)** : sur les mêmes jeux, niveaux ≥ 2 de `v6` ≥ 1,5 × ceux de `rcrn`.
- **H4 (M1)** : niveaux de `v6-noactive` ≤ 0,9 × ceux de `v6` (13 jeux tenus à l'écart, graines 4–8).
- **H5 (M2)** : niveaux de `v6-v5model` ≤ 0,9 × ceux de `v6` (mêmes jeux et graines).
- **H6 (M3)** : niveaux de `v6-noreplan` ≤ 0,9 × ceux de `v6` (mêmes jeux et graines).
- **H7 (contribution neuronale)** : niveaux de `v6-nonet` ≤ 0,9 × ceux de `v6` (mêmes jeux et graines). Si H7 est réfutée, tout
  gain est attribué aux mécanismes symboliques, et non au réseau RCRN.
- **H8 (secondaire, jeux générés de test)** : `v6` > `v5`, avec IC 95 % > 0.

Résultats décrits sans hypothèse :
- 25 jeux réels ;
- 12 jeux de développement ;
- actions par niveau ;
- plans démentis ;
- précision des modèles par type d'action ;
- hypothèses testées et réfutées avant la première victoire ;
- nombre de plantages (attendu : 0).

## Déroulement

1. Implémenter M1–M4 et leurs commutateurs d'ablation.
2. Développer sur les jeux générés de développement et sur les 12 jeux réels de développement.
3. Figer : addendum daté avec les empreintes du code, les réglages et les résultats de développement.
4. Évaluer selon les conditions ci-dessus avec `analyze.py`, écrit avant les parties de test.
