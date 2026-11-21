# Liaison rôle / entité — rapport

Protocole : `PREREGISTRATION.md` (amendements 1 et 2 avant tout entraînement). Résultats chiffrés complets : `RESULTS.md` (généré par `RoleBenchmark report`), données brutes `runs/eval_*.json`. Entraînement 24 époques, dernier instantané, aucune sélection ; B2K/RB/RBK : 10 graines, RBd : 5 ; A2 et B2 : modèles existants (10 graines). Environ 195 s d'entraînement par modèle pour tous les bras (RB n'ajoute pas de coût mesurable).

## Verdict honnête
Sur ce banc, le mécanisme RB **corrige le motif de défaillance ciblé** (collapse tout-ou-rien du pointeur A sur un objectif de NO_COMPUTE) mais **n'apporte pas de gain de transfert démontrable au-delà de ce que font les données**, et le corpus de liaison K lui-même dégrade le transfert temporel dans quelques graines. Statut des hypothèses (critères appliqués sans modification) :

| hypothèse | résultat |
|---|---|
| H-RB1 NO_COMPUTE sain ≥ 9/10 et aucun collapse du pointeur A | RB 10/10, RBK 10/10, 0 collapse ; B2 8/10 (graines 3 et 5), B2K 10/10 : **confirmée** pour RB et RBK (mais B2K, sans le mécanisme, atteint aussi 10/10) |
| H-RB2 COMPOSITE(RBK) ≥ B2K + 0,05, p < 0,05 | +0,011, p = 0,50 : **non confirmée** |
| H-RB3 COMPOSITE(RB) ≥ B2 + 0,05, p < 0,05 | +0,115 (dû aux deux graines effondrées de B2), p = 0,125 (Wilcoxon exact, n = 2 différences non nulles) : **non confirmée** |
| H-RB4 taux BIND-OK RBK ≥ 0,8 et écart-type < B2K | 8/10 = 0,80, écart-type 0,000 contre 0,033 : confirmée de justesse, mais voir ci-dessous (les 2 graines non OK de RBK le sont par la non-régression S1/CONTROL_LOOKUP) |
| H-RB5 non-régression | RB : confirmée (S1 0,98, moyennes dans la tolérance) ; **RBK : non confirmée** (S1 moyen 0,89 contre 1,00 ; CONTROL_LOOKUP 0,97 contre 1,00) |
| H-RB6 défauts identiques | confirmée par `RoleBindingDefaultsTest` ; la suite complète est discutée plus bas |
| H-RB7 RB − RBd (protection des mots de relation contre l'anonymisation) | +0,000 sur 5 graines : aucune différence mesurable ; la conjecture « le nameDropout sur prédicat/objectif cause le collapse » n'est ni confirmée ni infirmée (RBd sain 5/5 sans cette protection, donc la factorisation suffit à elle seule sur ces graines) |
| Clause négative | COMPOSITE(RBK) − COMPOSITE(B2K) = +0,011 (dans ±0,03) : **« les données suffisent »** pour le transfert (noms, domaine, taille, inversion) |

## Résultats par bras (taux de graines, Wilson 95 %)
BIND-OK : A2 10/10 ; B2 8/10 [0,49 ; 0,94] ; B2K 7/10 [0,40 ; 0,89] ; RB 9/10 [0,60 ; 0,98] ; RBK 8/10 ; RBd 5/5. NO_COMPUTE sain : A2 10/10, B2 8/10, B2K/RB/RBK 10/10. COMPOSITE moyen : A2 1,000 ; B2 0,885 ± 0,234 ; B2K 0,989 ± 0,033 ; RB 1,000 ± 0,000 ; RBK 1,000 ± 0,000. Avec 10 graines les intervalles de Wilson se recouvrent largement : aucune différence de taux entre bras n'est statistiquement établie.

## Ce qui est appris, et ce qui est visible
- **Le banc est saturé** (amendement 2) : tout modèle sain, y compris A2 et B2 sans corpus de liaison, fait 100 % sur les entités inédites, le domaine réservé, plus d'entités et l'inversion de la relation. Les écarts viennent exclusivement des collapses de graine.
- **B2 : 2 graines effondrées sur 10** (3 et 5), COMPOSITE 0,47 et 0,41, pointeur A à 0,00 sur un objectif, `inv.*.pair` = 0 : le modèle choisit systématiquement l'autre fait du même sujet. **RB et RBK n'en ont aucune** sur 10 graines, A2 non plus. Mais l'échantillon est petit : 2/10 contre 0/10 n'est pas significatif (Fisher bilatéral ≈ 0,47), et B2K (sans RB) est aussi à 0/10 collapse sur NO_COMPUTE.
- **Raccourci entité → rôle observé chez B2K (graine 5)** : IID 1,00, cellules vues 1,00, mais COMBO_D 0,52 et COMBO_P 0,39 (cellules retenues du corpus K) et inversion SEEN_D 0,72 : c'est le raccourci prédit (l'entité détermine le rôle appris). **Aucun RB ni RBK n'a ce défaut** (COMBO 1,00 partout, 10/10 graines). C'est le seul résultat de transfert où le mécanisme se distingue, sur UNE graine de B2K sur 10 : indicatif, pas démontré.
- **Mécanisme du test de capacité** : le mécanisme réglé à la main exprime la liaison et reste invariant au remplacement des entités (test JUnit). L'entraînement la retrouve dans 10/10 graines de RB et RBK sur ce banc.

## Échecs et effets indésirables
- **Non-régression temporelle S1** : B2K graine 6 : 0,00 ; B2K graine 1 : 0,63 ; RBK graine 6 : 0,00 ; RBK graine 3 : 0,91 ; RB graine 3 : 0,80 ; B2 : 1,00 partout. Les deux bras avec corpus K (mêmes 1000 sessions d'origine sous-échantillonnées par graine) montrent un effondrement de S1 à la graine 6, ce qui pointe vers le corpus K ou le sous-échantillonnage, pas vers RB. Cause **non analysée** ici (pas d'étude de S1 détaillée). CONTROL_LOOKUP : RBK graine 7 = 0,66 (non analysé).
- BIND-OK échoue donc, pour B2K (graines 1, 5, 6), RB (3) et RBK (6, 7), par S1/CONTROL_LOOKUP ou COMBO, jamais par les cellules de liaison pour RB/RBK.

## Exécution exacte contre stratégie apprise
Calculés exactement (Java) : valeurs lues et résultats d'opérations (non sollicités par les cellules de liaison, qui sont des lectures). Appris : choix du fait (pointeur A), de B, arrêt, opération, affectation latente des rôles. Les cellules de liaison ne mesurent que la stratégie apprise ; l'arithmétique n'est testée que par la non-régression (S1, IID physique).

## Tests
Suite ciblée du protocole : 17 tests, verts. Suite complète `mvn -o test -Dtest='fr.rcrn.**.*Test'` (journal `runs/mvn_test.txt`) : 176 tests, 8 échecs et 1 erreur dans `TrainingIntegrityTest.test13_gradientsReachEveryModule`, `PlanningAndContextTest.test04`, `CestExtensionTest.cest15_acceptance_compositionalGeneralization_NOT_SATISFIED`, 5 dans `ThoughtsAndReasoningTest` (dont `test01` en erreur). Ces classes ne touchent pas au code modifié par défaut (drapeau éteint, vérifié identique à la référence d'avant modification) ; la comparaison avec la base 4bfa5df est lancée sur worktree `/tmp/deepnet-base` (sortie `/tmp/roles_scratch/base_tests.txt`) et n'était pas disponible à la rédaction : **à vérifier avant de conclure que ces échecs sont préexistants**. CEST-15 n'a pas été modifié (seuil 0,50).

## Limites
Banc saturé ; monde et vocabulaire minuscules (2 prédicats, 2 objectifs, pas de prédicat nouveau) ; RB n'agit que sur le pointeur A et le « pooled » ; 10 graines (5 pour RBd) : écarts de taux non significatifs ; corpus K = données enrichies (le contrôle B2K sépare données et mécanisme, et montre que les données suffisent presque) ; arithmétique à rôles inversés et séquences AFTER inversées non testées ; la dégradation de S1 par le corpus K n'est pas expliquée ; la liaison de type TEM reste une hypothèse inspirante.

## Reproduction
`flock -w 43200 /tmp/deepnet-heavy.lock bash /tmp/roles_scratch/run_all.sh` (train, eval, report, mvn test) depuis `/home/eric/git/deepnet-roles` ; classes copiées dans `/tmp/roles_cls` ; rapport seul : `java -cp /tmp/roles_cls:$(cat /home/eric/.claude/jobs/9cba98b1/tmp/cp.txt) fr.rcrn.diagnostics.RoleBenchmark report`.
