# Rapport v17 — langage conceptuel compositionnel : expressivité, induction, réutilisation (2 décembre 2026)

Préenregistrement : `PREREGISTRATION_V17.md` (gel sha256 : `addendum-freeze.md`). Code : `lang/`. Sorties : `lang/langtests-output*.txt`, `lang/langtests-results*.json`, `lang/results-exp1.jsonl` (391 lignes), `lang/exp1-analysis.txt`, `lang/libs.pkl`. Aucun commit, push ni fusion ; jeux réservés et split de test non consultés ; pas de phase 5. **Résultat global : négatif.** Le langage enrichi apporte un gain réel mais partiel ; la découverte autonome, l'oracle et la réutilisation ne satisfont pas leurs critères. Aucun seuil n'a été modifié.

## 1. Tests cognitifs LANG-01..12 (5 instances par test)
Première exécution : 2/12. Après deux correctifs de banc documentés (LANG-01 : appariement par taille dégénéré avec p = 3 ; LANG-11 : métrique indéfinie en contexte sans ouverture, remplacée par la spécificité), **3/12 critères satisfaits**.

| Test | Critère | Résultat | Verdict |
|---|---|---|---|
| LANG-01 relation entre propriétés | Q(L1) ≥ 0,90 dans ≥ 4/5 ; L1 − L0 ≥ 0,20 | L1 = 1,0 / 1,0 / 1,0 / 0,9 / 1,0 ; L0 = 0,5 partout | **satisfait** |
| LANG-02 abstraction des identités | Q_B(L1) ≥ 0,85 ; L0 ≤ 0,65 | 0,95 contre 0,50 | **satisfait** |
| LANG-03 condition contextuelle | Q ≥ 0,85 **et** littéral `zR` dans ≥ 3/5 | Q = 0,91–0,97 ; `zR` dans 0/5 règles | non satisfait (précision atteinte sans le littéral attendu : la règle trouve un substitut) |
| LANG-04 conditions conjointes | Q ≥ 0,80 ; ≥ 2 `zR` dans ≥ 2/5 | Q = 0,88 ; 1 `zR` | non satisfait |
| LANG-05 état latent | Q ≥ 0,85 ; registre dans ≥ 3/5 | Q = 0,72–0,78 ; registre 5/5 | non satisfait (le registre est découvert, la précision est insuffisante) |
| LANG-06 dépendance temporelle | Q ≥ 0,85 | 0,72 ou 0,97 selon l'instance (moyenne 0,82) | non satisfait |
| LANG-07 réutilisation (N = 60) | L1C − L1 ≥ 0,10 ; vs L1W ≥ 0,05 ; bibliothèque erronée ≤ 0,03 | Q identique (0,81) pour L1, L1C, L1W, L1Cx | non satisfait (aucun effet de la bibliothèque) |
| LANG-08 construction à partir de concepts | composition + gain ≥ 0,10 | Q = 0,50 partout ; composition 0/5 | non satisfait |
| LANG-09 corrélation / causalité | leurre absent avec interventions dans ≥ 4/5 | leurre présent dans 4/5 règles avec interventions ; Q = 0,91 avec interventions, 0,50 sur le journal confondu | non satisfait |
| LANG-10 analogie superficielle | Q ≥ 0,85, couleur retenue ≥ 4/5 | Q = 0,93–1,0 ; couleur 5/5 | **satisfait** |
| LANG-11 révision sans destruction (H7 mesurable) | Q(lampe allumée) ≥ 0,90 ; spécificité(lampe éteinte) ≥ 0,85 | 0,87 ; 0,90 (phase 1 seule : 0,99 ; 0,84) | non satisfait (la préservation baisse de 0,99 à 0,87, la correction passe de 0,84 à 0,90) |
| LANG-12 coût d'acquisition | médiane L1C / L1 ≤ 0,6 | 40, 160, 160, 160, 160 pour les trois conditions | non satisfait (aucun effet) |

Tests de conformité : 7/7 passent (sémantique des littéraux, budget, positivité, dédoublonnage) ; ils ne prouvent rien sur la capacité.
Lecture : le langage relationnel et l'abstraction des identités **fonctionnent sur des mondes minimaux** (LANG-01, 02, 10). La condition contextuelle, l'état latent, la dépendance temporelle et la causalité restent imprécis ; **la réutilisation et la composition ne sont pas démontrées** (LANG-07, 08, 12 : aucune différence mesurable ; la réduction de description accordée au concept réutilisé, ≈ 5 bits, est trop faible pour modifier le classement des hypothèses).

## 2. Expérience 1 (environnements cogd de validation, unité = environnement)
Environnements : 12 EXCH/UNLOCK2 (tous `succ = 0`) et 5 SEQ ; 3 environnements exclus. Bibliothèque : 21 squelettes issus de 9 environnements de développement sur 25 (seuil Q ≥ 0,90).

| Hypothèse | Résultat | Verdict |
|---|---|---|
| E1 représentabilité (O1 ≥ 0,90 dans ≥ 70 % ; O0 < 0,70 dans ≥ 70 % ; SEQ O1 < 0,90 dans ≥ 80 %) | O1 ≥ 0,90 : **25 %** (3/12) ; O0 < 0,70 : 83 % ; SEQ O1 < 0,90 : 50 % | **réfutée** |
| E2 découverte autonome (L1 ≥ 0,85 dans ≥ 50 % ; L1 − L0 ≥ 0,20, IC > 0) | 33 % ; L1 − L0 = **+0,178 [0,066 ; 0,294]** | **réfutée** (gain significatif mais sous le seuil) |
| E3 décomposition (L1 > L0i et L1r) | L1 − L0i = +0,117 [0,025 ; 0,221] ; L1 − L1r = +0,033 [−0,067 ; 0,141] | réfutée (la relation fait l'essentiel du gain ; les invariants seuls n'apportent rien) |
| E4 réutilisation (N = 100) | L1C − L1 = +0,052 [−0,000 ; 0,114] ; L1C − L1W = +0,049 [−0,004 ; 0,110] ; L1Cx − L1 = −0,007 | **réfutée** (tendance positive, seuils non atteints, IC contenant 0) |
| E5 écart à l'oracle | Q(O1) − Q(L1, 900) = −0,039 [−0,095 ; 0,009] | pas de déficit D2 déclaré (l'oracle n'est pas meilleur que L1) |
| E6 non-nuisance (`succ ≠ 0`) | aucun environnement `succ ≠ 0` dans l'échantillon (12 EXCH/UNLOCK2 `succ = 0`) | **non évaluable** (compté « réfutée » par la règle du script) |
| Reproductibilité (L1, N = 100) | écart > 0,15 dans 44 % des environnements | critère d'échec (vi) atteint (> 30 %) |

Q moyen par famille (N = 900) : L0 0,54 (EXCH) / 0,61 (UNLOCK2) ; L1r 0,67 / 0,75 ; L1 0,74 / 0,76 ; L1C 0,77 / 0,76 ; O1 (2 700 événements) 0,70 / 0,73 ; O0 0,52 / 0,65. À N = 100 : L1 0,58 / 0,60 ; L1C 0,68 / 0,64.
SEQ : Q de 0,82–0,95 pour toutes les conditions, **non interprétable** : la tranche (tous les éléments de la séquence) est dominée par des événements triviaux ; ce n'est pas une preuve de représentabilité.

**Diagnostic post-hoc (non préenregistré, `lang/diag_rep.py`)** sur sept environnements : énumération exhaustive des règles à deux littéraux [Y à l'emplacement de la main, égalité d'un attribut]. Meilleure précision : 03-6 = 1,00 ; 12-6 = 0,87 ; 11-6 = 0,84 ; 05-7 = 0,76 ; 02-6 = 0,64 ; 08-6 = 0,54 ; 06-6 = 0,51. Donc **la règle simple « emplacement + égalité » n'explique pas le mécanisme dans la majorité de ces environnements, même par énumération** : l'échec de O1 n'est pas (seulement) un échec de recherche. L'hypothèse de l'audit (Exch et Unlock2 représentables en L1 avec `succ = 0`) n'est **pas confirmée** ; la cause (perception des attributs de l'emplacement et des cibles — rotations aléatoires, rôles par position, effets visuels qui modifient les masques — ou mécanismes plus riches que prévu) n'est pas identifiée. Elle ne l'est qu'en partie : la relation d'égalité est bien trouvée là où la perception est propre (03-6, 04-7, 05-6).

## 3. Réponses aux questions du rapport
1. **Connaissances impossibles à représenter auparavant** : toute égalité entre propriétés de deux objets, l'état transitoire, l'ordre, la dépendance entre étapes (`AUDIT_V17_MATRIX.md`). L0 ne dépasse pas 0,5–0,65 de précision sur la tranche des portes dans tous les tests où la relation est nécessaire.
2. **Désormais représentables** : égalité/inégalité/ordre d'attributs, seuils de position, registre latent, préconditions unaires. Démontré sur mondes minimaux (LANG-01/02/10) ; sur cogd, partiellement (voir 2).
3. **Découvertes sans intervention humaine** : l'égalité d'attribut avec abstraction des identités (LANG-01/02), l'attribut pertinent (LANG-10 : couleur retenue 5/5 contre un leurre de forme), un registre latent (5/5 dans LANG-05, mais précision 0,72–0,78). Sur cogd, L1 gagne +0,18 en moyenne par rapport à L0 sans atteindre le seuil.
4. **Propriétés pertinentes** : oui dans les mondes minimaux (LANG-01, 10) ; sur cogd, l'attribut est souvent mal choisi (règles absurdes comme `eq(h,y)`, qui n'ont aucun sens physique mais gagnent en MDL dans des données pauvres).
5. **Conditions d'application** : partiellement (LANG-03 : précision élevée mais condition non représentée comme prévu ; LANG-04 : un littéral sur deux).
6. **États latents** : le registre est choisi systématiquement (LANG-05) mais ne donne pas la précision attendue (0,72–0,78).
7. **Réutilisation dans une situation inconnue** : **non démontrée**. LANG-07/12 : aucun effet ; expérience 1 : +0,05 [−0,00 ; 0,11] à N = 100, non confirmé par la préinscription et non distinct de la recherche élargie (+0,05 [−0,004 ; 0,110]). La bibliothèque contient des squelettes spurieux (p. ex. `eq(w,ori)`), admis par le seuil de précision sur un seul environnement.
8. **Construire une connaissance à partir d'autres** : **non démontré** (LANG-08 : Q = 0,50, composition 0/5).
9. **Déficits persistants entre agent et oracle** : sur cogd, l'oracle (même moteur, 3× données) n'est pas meilleur que l'agent (−0,04) : **le plafond est celui du langage, de la perception ou de la recherche, pas des données (D3 exclu)**. D2 (induction) non déclaré par la règle préenregistrée ; la distinction D1 (langage) / perception / recherche n'est pas close.
10. **Extension de l'architecture justifiée ?** **Non, pas en l'état.** Critères d'arrêt de §6 : E1 échoue → s'arrêter et identifier la primitive manquante. Aucune évaluation décisionnelle (planification, coût censuré) n'a été lancée.

## 4. Verdict sur la question centrale
Un agent doté de primitives générales **peut** découvrir de façon autonome une relation d'égalité entre propriétés et l'abstraire dans des mondes minimaux (3 critères satisfaits), et un langage relationnel améliore significativement la précision sur les portes de cogd par rapport au langage actuel (+0,18, IC > 0). **Il n'a pas été démontré** qu'il construit progressivement un vocabulaire réutilisable ni qu'il compose des concepts acquis : les contrôles (recherche élargie, bibliothèque erronée) n'ont pas été battus de façon concluante, et les critères de réutilisation ne sont pas satisfaits.

## 5. Limites et réserves
- Le « langage actuel L0 » est la restriction de langage du **moteur d'induction commun**, pas `ConceptMemory` lui-même : l'expérience isole le langage, pas l'implémentation de v12.
- Perception fournie (composantes connexes, invariants géométriques) ; la tranche d'évaluation et `succ` sont des mesures privilégiées jamais données à l'agent.
- Tests LANG : mondes synthétiques minimaux écrits par nous ; deux correctifs de banc après première exécution (consignés). Les critères sont inchangés.
- La spécification de réutilisation (rabais MDL ≈ 5 bits) est une première version ; son inefficacité est un résultat sur cette spécification, pas sur la réutilisation en général.
- E6 non évaluable ; SEQ non interprétable ; un diagnostic post-hoc est rapporté comme tel.
- Aucun jeu ARC réservé ni split de test n'a été utilisé ; la décision n'a pas été évaluée.

## 6. Suite possible (hypothèses nouvelles, non lancées)
1. Identifier pourquoi la règle « emplacement + égalité » échoue dans 06-6, 08-6, 02-6 (inspection des attributs perçus par événement, dans un banc de **développement** d'abord) : perception ou mécanisme.
2. Rendre la réutilisation mesurable : bibliothèque filtrée par plusieurs environnements, rabais proportionnel à l'économie de données réellement observée, non à un nombre de bits fixe.
3. Seconde variable liée et négation pour SEQ et pour les dépendances à deux entités.
4. Seulement ensuite, l'évaluation décisionnelle avec le planificateur v16.
