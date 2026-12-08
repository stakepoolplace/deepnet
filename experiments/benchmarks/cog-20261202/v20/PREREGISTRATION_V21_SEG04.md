# Préenregistrement V21 — SEG-04 : proposition statistique et sélection fonctionnelle des unités (validation de l'instrument, puis pilote borné conditionnel)
Rédigé avant exécution (essais techniques de 60 mises à jour, init 99, monde 17, hors analyse ; contrôles `seg04/selftest-seg05.txt`, 14/14). Protocole indépendant de SEG-03, dont aucun résultat n'est modifié.

## Défauts de SEG-03 corrigés
1. **Seconde tâche sans influence sur la segmentation.** Ici, la segmentation est la bibliothèque d'unités (découpage glouton par plus long appariement). T2 (expérience sur fragment) envoie un gradient aux plongements des unités (contrôle 11–12). L'utilité de chaque unité, calculée par retrait et redécoupage sur des expériences de validation, inclut T2. L'influence de T2 sur les décisions discrètes est mesurée : nombre de décisions qui changent si T2 est retirée de l'utilité.
2. **T3 redondant avec T1.** T3 (évaluation, non entraînée) est une sélection orientée par un but **dans un flux non délimité** : choisir, parmi les fragments de 1 ou 2 unités du découpage du modèle, celui qui mène de l'état de départ au but. La réussite est vérifiée par exécution, et toute solution fonctionnellement équivalente est acceptée. La tâche exige de localiser une unité fonctionnelle ; elle ne se réduit pas à T1 à un mot.
3. **Nouvelles réalisations non identifiables sans expérience.** Une phase d'expérience fournit 20 flux contenant les variantes retenues, avec leurs conséquences, et 60 expériences sur fragments. L'identifiabilité symbolique est vérifiée : effet unique par variante, contrôlé dans chaque exécution. Pendant cette phase, seuls les plongements d'unités sont mis à jour.

## Instrument (`Seg05`, classes `/tmp/icl-rel45`)
- Lexique AbsWorld. Flux de lettres et état initial x0.
- L'environnement **exécute** toute chaîne de lettres depuis un état : décodage robuste, un mot incomplet n'a aucun effet.
- **T1** : conséquence du flux.
- **T2** : l'agent applique isolément 1 ou 2 unités consécutives de **son** découpage depuis un état aléatoire et observe le résultat. C'est un objectif construit depuis les observations : il n'utilise aucune frontière du générateur.
- Opérateur **TREE** commun (`lnc(Mlp(2D,128,D))`, parenthésages aléatoires sur [x0, unités]), identique dans toutes les conditions.
- 3 000 mises à jour ; par mise à jour, 32 T1 et 16 T2.

**Conditions**

| Condition | Unités |
|---|---|
| S0 | lettres seules |
| S1 | 60 candidats statistiques (variété d'accesseurs, longueurs 2–8, chevauchements admis), sans sélection |
| S2 | S1 + sélection fonctionnelle |
| S3 | 60 candidats aléatoires (longueurs appariées à S1) + sélection |
| S4 | mots exacts (**privilégié**) |
| SEQ | contrôle : séquence entière comme une seule unité, encodeur récurrent |
| W2 | contrôle **privilégié** : mots exacts + paires de mots adjacentes |

- **Sélection fonctionnelle** (S2, S3) : deux rondes, après 1 000 et 2 000 mises à jour. Pour chaque candidat actif, on calcule l'utilité, puis on abandonne ceux dont l'utilité est ≤ 0. Les lettres ne sont jamais abandonnées.
  - **Utilité** = Σ (perte T1 + T2 sans l'unité − avec) / |VAL|.
  - VAL : 200 T1 + 200 T2, **expériences indépendantes** du corpus de proposition (2 000 flux) et des tirages d'entraînement.
- Aucune frontière ni identité fonctionnelle n'est fournie au réseau dans S0–S3. L'appartenance d'un candidat aux vrais mots ne sert qu'au **diagnostic**.

## Phase V — validation de l'instrument
Conditions S4, S0, SEQ, W2, S1. Unités (init, monde) = (1, 17) et (2, 3), soit 10 exécutions. L'instrument est validé si **tous** les critères suivants tiennent, dans les 2 unités :
- **V1 (une segmentation fonctionnelle résout les tâches)** : S4 obtient
  - T1 K1–K4 ≥ 0,95 et K8 ≥ 0,85 ;
  - T3 ≥ 0,85 ;
  - mots isolés ≥ 0,90 ;
  - nouvelles réalisations après expérience, K2 ≥ 0,80.
- **V2 (l'utilité des unités intermédiaires est mesurable)** : T3(S4) − T3(S0) ≥ 0,30 et T3(S4) − T3(SEQ) ≥ 0,30. T1 est rapporté pour chacune, ce qui permet de voir si les solutions dégénérées résolvent T1 mais pas le transfert. W2 contre S4 est descriptif.
- **V3 (couverture de la proposition)** : rappel des vrais mots ≥ 0,90 parmi les 60 candidats statistiques.
- **V4 (signal de sélection)** : sur S1, AUC de l'utilité (T1 + T2) pour les vrais mots ≥ 0,75.

## Phase P1 — pilote (lancé seulement si la phase V est validée)
S0, S1, S2, S3, S4 × unités (1, 17), (2, 3), (3, 5) : 15 exécutions, mêmes réglages.

**Contrastes principaux** (réussite T3 ; Δ ≥ 0,15 et séparation min > max) :
- **C1 : S2 vs S1**, effet de la sélection ;
- **C2 : S2 vs S3**, effet de la proposition statistique.

**Critère « unités fonctionnelles découvertes »** pour S2, dans ≥ 2/3 unités :
- T3 ≥ 0,85 ;
- K8 ≥ 0,85 ;
- substitution (même effet inchangé et ressemblant correct) ≥ 0,90 ;
- nouvelles réalisations après expérience, K2 ≥ 0,80.

La composition de la bibliothèque est descriptive (vrais mots actifs, candidats non-mots) : les regroupements fonctionnellement équivalents, comme des paires de mots, ne sont pas pénalisés.

Coûts rapportés :
- compositions par flux ;
- taille de la bibliothèque ;
- requêtes à l'environnement, sélection comprise ;
- temps.

## Arrêt
- Si la phase V échoue, P1 n'est pas lancé et le défaut est rapporté.
- Les régimes développementaux D0–D3 ne seront exploités que si P1 montre un bras apprenable.
- Aucune extension sans nouveau préenregistrement.

## Addendum 1, écrit APRÈS observation de la phase V (`seg04/V/REPORT_PHASE_V.md`) et AVANT toute exécution de P1 — phase V′
- **Constat.** V2 échoue pour SEQ parce que le budget d'évaluation de T3 n'était pas apparié : SEQ évalue tous les fragments, ≈ 108, contre ≈ 6.
- **Correction** (classes `/tmp/icl-rel47`, qui ajoutent seulement la mesure) : **T3 à budget apparié B = 8**. Quand un modèle propose plus de 8 fragments candidats, 8 sont tirés au hasard avec une graine fixe. Le T3 sans budget et le nombre de candidats évalués restent rapportés.
- **Phase V′.** S4, S0, SEQ et S1 × unités (1, 17) et (2, 3), soit 8 exécutions : mêmes graines, même entraînement déterministe que V, seule la mesure est ajoutée.
- **Critère V2′.** T3_BUDGET8(S4) − T3_BUDGET8(S0) ≥ 0,30 **et** T3_BUDGET8(S4) − T3_BUDGET8(SEQ) ≥ 0,30, dans les 2 unités. V1, V3 et V4 restent ceux de la phase V, déjà satisfaits.
- **Si V′ est validée**, P1 est lancé avec les classes `/tmp/icl-rel47`. Les contrastes C1/C2 et le critère « unités fonctionnelles découvertes » portent alors sur **T3_BUDGET8** au lieu de T3 sans budget, avec les mêmes seuils. Le T3 sans budget devient descriptif.
- Ce changement de mesure est déclaré post-observation de V. Il est antérieur à toute observation de S2 et S3, et aucun seuil n'est modifié.
