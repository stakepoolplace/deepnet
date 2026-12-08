# v18 — phase 1 : diagnostic de la représentation (3 décembre 2026)

Périmètre : environnements de **développement** (menus « dev » réaffectés à EXCH/UNLOCK2 par `devval.py`, graines 0-5) ; aucune validation, aucun test, aucun jeu réservé ; aucun commit/push/fusion. Préenregistrement : `PREREGISTRATION_V18_C1.md` (gel : `freeze-c1.txt`). Sorties : `results-c1.jsonl`, `c1-analysis.txt`. Phase 1 seulement : SEQ, identifiabilité et métriques d'événements rares restent à faire.

## Résultat principal
**La première divergence identifiée est dans la perception (P), pas dans le langage.** Le perceur v17 ignorait les rangées ≥ 60 (pour écarter la jauge, rangées 62-63) alors que la main/le jeton occupe les rangées 56-61 : tout objet de taille 2 tenu en main était tronqué (6×6 → 6×4 ou 2×4…), donc forme, motif normalisé, orientation et nombre de pixels de la main différaient de ceux de l'acteur correspondant. La relation d'égalité exigée par la règle réelle ne pouvait pas être vraie.
- Audit direct (`diag_p.py`, 8 environnements) : fidélité de forme main/acteur 0,00–0,82 en v17 selon l'environnement, 1,00 partout avec coupe à 62.
- C1 (24 environnements de dév., mêmes transitions pour toutes les conditions) : Q sur les portes, A (perceur v17) 0,81 → B (perceur v18) 0,968 ; **B − A = +0,224 [+0,121 ; +0,326]** sur les 17 environnements affectés, **0,000** sur les 7 autres (H-P confirmée, les deux volets). Exemples : 02-3 0,55 → 1,00 ; 06-0 0,48 → 1,00 ; 12-0 0,54 → 1,00 ; 04-2 0,50 → 0,95. Q(B) ≥ 0,90 dans 23/24 environnements avec **la règle simple « Y en zone de main ∧ égalité d'un attribut »** (H-R confirmée à 96 %, plafond à sélection privilégiée de l'attribut, pas une capacité d'induction).
- Conséquence : les échecs 06-6, 08-6, 02-6 de v17 (Q 0,51–0,64) s'expliquent, au moins en grande partie, par ce défaut d'instrument (même motif que les analogues 06-0, 02-3, 12-0). **v17 ne mesurait donc pas l'expressivité du langage** sur ces environnements : ses conclusions E1/E2 (O1 ≈ 25 %) et le diagnostic « mécanisme plus riche que prévu » sont invalidés pour les environnements à objets de taille 2. Les résultats LANG-01..12 (mondes synthétiques) ne sont pas concernés.

## Autres défauts de mesure v17 établis par inspection
1. `succ` n'était mesuré qu'au niveau 0 ; il change en cours d'environnement (analogue 06-0 : 0,0,1,1,1). E6 « non évaluable » reposait sur cette mesure.
2. La tranche (`gate_keys`) n'était définie que sur la disposition du niveau 0 ; v18 la définit par cellule générateur, tous niveaux.
3. L'exploration aléatoire n'atteint jamais le niveau 2 (06-0, 06-2, 06-3 : 100 % des événements au niveau 0 ; 06-5 : niveaux 0-1). **Les régimes `succ ≠ 0` ne sont donc jamais observés par ces données** : H-S et H-L de C1 sont **non évaluables** (le script les imprime « REFUTEE » par la règle mécanique ; ce n'est pas un résultat, Δ = 0 car aucun événement de régime 1 n'existe). Aucun seuil n'est modifié ; C2 devra préenregistrer un protocole de collecte atteignant ces niveaux (instrument privilégié ou politique d'exploration), ce qui est distinct de « nouvelle stratégie d'exploration » de l'agent.

## Représentation de l'état (S)
`diag_s.py`/`run_s2.py` : sur 9 environnements Key/Switch/Match et 9 environnements Exch/Unlock2/Seq de dév., **0 conflit** (même état perçu + même clic, résultat réel différent), avec ou sans historique de 2 clics. L'état persistant pertinent (main/jeton, objets restants) est visible ; pas de non-identifiabilité observée dans ce périmètre. C − B = 0 trivialement (un seul régime observé) : H-S non testée, pas réfutée. Réserve : Seq (magnitude cachée) n'est pas analysé ici.

## Matrice (périmètre : dév., niveaux 0-1 effectivement visités)
| Famille | Perception | Objets | État | Représentable (langage actuel + égalité, règle à 2 littéraux) | Identifiable | Induction effective | Preuves | Incertitudes |
|---|---|---|---|---|---|---|---|---|
| Exch (succ=0, niveaux visités) | défaut v17 corrigé (clip 1,0 sur 02-3, 06-0, 12-x) | suffisante après correction | suffisant (0 conflit) | oui : Q = 0,97–1,00 | oui | non mesurée en v18 (sélection privilégiée) | C1 B, `diag_p.py` | régimes `succ ≠ 0` non observés |
| Unlock2 (succ=0) | idem | suffisante | suffisant | quasi : Q = 0,86–0,97 (TNR 0,72–0,94) | oui sauf résidu | non mesurée | C1 | faux positifs résiduels 5–28 % (cause non analysée : coffre/clé 2 ?) |
| Key/Switch dév. | corrigée | suffisante | suffisant | oui (v12–v17) | oui | cf. v12–v16 | diag_s | — |
| Seq | non examinée | — | non examiné | non évaluée (tranche v17 triviale) | — | — | — | métrique SEQ à construire (phase 2) |
| Régimes `succ ≠ 0` | — | — | — | non testé | — | — | — | données absentes |

## Réponse provisoire à la question centrale
Sur ce périmètre, l'agent v17 échouait **parce que sa représentation perceptive des objets tenus était corrompue**, non parce que le langage relationnel manquait d'expressivité ni parce que l'état était sous-spécifié. L'état (S) et la tâche d'égalité (L) restent à tester sur des données atteignant les niveaux à régime différent et sur Seq. L'induction (I) n'est pas isolée ici ; elle devra l'être par comparaison entre la meilleure règle apprise (v17 MDL) et le plafond B, sur ces mêmes données.

## Modification minimale justifiée à ce stade
Corriger la perception (coupe à 62 / exclure la jauge par sa position réelle) ; **refaire la mesure v17 L1 sur des environnements de développement avec ce perceur** avant tout autre changement de langage ou de bibliothèque. Aucune évolution de l'architecture n'est justifiée par les données actuelles.

## Suite proposée (non lancée)
C2 (préenregistré avant exécution) : (a) rejouer l'induction v17 avec le perceur v18 sur dév. (isole I) ; (b) collecte atteignant les niveaux ≥ 2 pour H-S/H-L ; (c) métriques stratifiées pour SEQ (changements/absences, événements rares, transitions discriminantes, causalement pertinents) ; (d) identifiabilité des cas résiduels (Unlock2 faux positifs).
