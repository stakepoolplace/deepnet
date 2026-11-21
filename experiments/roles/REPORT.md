# Liaison rôle / entité — rapport (ÉTAT INTERMÉDIAIRE : entraînement/benchmark en attente du verrou)

Statut honnête au 2026-11-21 : pré-enregistrement, implémentation et tests sont livrés et committés ; l'entraînement et le benchmark (bras B2K, RB, RBK, RBd ; évaluation de A2, B2 existants) sont LANCÉS mais en file d'attente sur `/tmp/deepnet-heavy.lock` (détenu par une autre chaîne d'expériences). AUCUN résultat d'entraînement n'existe encore : aucune hypothèse H-RB1..7 n'est tranchée. Ne pas lire ce document comme un verdict.

## Ce qui est établi (hors entraînement)
- Étude du code : le raisonneur ne reçoit aucune affectation de rôle (cf. PREREGISTRATION.md § 0).
- Diagnostic de la défaillance NO_COMPUTE (modèles existants, lecture seule) : dans B2 graines 3 et 5, exactitude du pointeur A (forçage) = 0,00 pour un objectif (graine 3 LOCATE, graine 5 IDENTIFY) ; compétence et pointeur B à 1,00 ; les 10 A2 sont sains. Le modèle choisit de façon déterministe l'autre fait du même sujet : inversion de rôle, pas perte de liaison sujet-fait.
- Effet plafond du banc (amendement 2) : A2 et B2 sains (graine 1) font 100/100 sur les 11 cellules ; B2 graine 3 (effondré) 43–81/100. Le banc mesure surtout la fiabilité entre graines ; H-RB2/H-RB3 risquent de rester non confirmées sauf collapse ou raccourci entité→rôle chez B2K.
- Tests JUnit (17, verts) : défauts identiques à des références capturées avant modification (somme de contrôle d'initialisation, pertes, décisions, modèles déjà entraînés rechargés), gradients par différences finies (voies brute et anonymisable), séparation structure/contenu (a_f identique sous remplacement de sujet/valeur/unité/domaine ; score séparable), mécanisme réglé à la main transférant sous noms remplacés et relation inversée (test de CAPACITÉ, pas d'apprentissage), banc disjoint par signature, déterminisme, petit entraînement de fumée.

## Reproduction
Worktree `/home/eric/git/deepnet-roles`, branche `roles-binding`. Le lancement est déjà en file :
`flock -w 43200 /tmp/deepnet-heavy.lock bash /tmp/roles_scratch/run_all.sh` (train threads=3, eval, report, puis `mvn -o test -Dtest='fr.rcrn.**.*Test'`), classes copiées dans `/tmp/roles_cls`, journal `experiments/roles/runs/log.txt`, résultats `experiments/roles/RESULTS.md` (généré). Relance manuelle du rapport : `java -cp /tmp/roles_cls:$(cat /home/eric/.claude/jobs/9cba98b1/tmp/cp.txt) fr.rcrn.diagnostics.RoleBenchmark report`.

## À compléter après exécution
Résultats par bras et graine, variance, échecs analysés, calculé exactement contre appris (§ 5 du pré-enregistrement), limites, verdict, y compris la clause négative (« les données suffisent »).
