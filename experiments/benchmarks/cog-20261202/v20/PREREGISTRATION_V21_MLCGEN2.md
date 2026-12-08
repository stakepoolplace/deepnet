# PRÉENREGISTREMENT V21 — MLC-GEN2 : confirmation indépendante de la généralisation associative — 2026-12-06 (nuit)
Directive « Généralisation associative, segmentation neuronale et développement cumulatif », §1. Fait suite à `REPORT_V21_MLCGEN.md` (exploratoire pour la partie conditionnelle).
- Code : `fr.rcrn.icl.MlcGen2` (classes `/tmp/icl-rel54`, copie figée `/tmp/mlcgen2-classes-frozen`), contrôles 28/28 (`mlcgen2/selftest-mlcgen2.txt`).
- **Rien n'a été exécuté avec ce code avant ce gel**, en dehors des contrôles techniques (60 mises à jour).

## Facteurs
- **Encodage de position** (même tronc, même initialisation par graine) :
  - **ABS** : plongement absolu appris ;
  - **REL** : biais d'attention relatif appris par tête, sur classes de distance 0…7, 8–15, ≥ 16 ;
  - **NOPE** : aucun encodage explicite, seul le masque causal.
- **Objectif** :
  - **M0** : réponse et perte prédictive sur le second élément de chaque paire ;
  - **M3** : M0 et objectifs intermédiaires **manuels**, conservés comme référence diagnostique. La contribution de l'objectif est séparée de celle de l'encodage par le plan factoriel.
- **Mondes**, différant par le format de surface et l'étiquetage des jetons :
  - F1 « clé = valeur ; » ;
  - F2 « valeur = clé ; », où la valeur précède la clé ;
  - F3 « clé valeur ; » ;
  - les jetons mots et couleurs sont réétiquetés par monde.
- **Entraînement** : np 2–5, sans intercalaires, départ en position 0. Lot 32, Adam lr 1e-3 avec montée sur 100 mises à jour, écrêtage 1,0.
- **Maîtrise** : np 3–5 ≥ 0,95 (200 épisodes chacun), stable sur deux évaluations consécutives (toutes les 250 mises à jour).

## Phase A — développement du budget (monde 0, jamais utilisé en confirmation)
- 18 exécutions : 3 encodages × 2 objectifs × 3 formats × graine 1. Arrêt à la maîtrise stable, au plus 12 000 mises à jour.
- **Règle de budget, par objectif, commune aux trois encodages** : B = 1,5 × la plus grande maîtrise stable parmi les 9 exécutions de développement de cet objectif qui maîtrisent, arrondi au multiple de 500 supérieur, borné à [1 500 ; 12 000].
- Si moins de 6/9 exécutions d'un objectif maîtrisent avant 12 000, B = 12 000 et l'objectif est déclaré **limité par l'apprentissage**.
- Le budget est consigné dans `mlcgen2/budget.txt` avant la phase B.

## Phase B — confirmation
- 54 exécutions : 3 encodages × 2 objectifs × 3 mondes (F1/monde 1, F2/monde 2, F3/monde 3) × graines 101–103. Budget fixe B, sans arrêt anticipé.
- Toutes les exécutions sont rapportées.
- **Généralisation** d'une exécution : np 6, 7 et 8 (jamais vus) ≥ 0,90 chacun.

### Critères principaux (sur toutes les exécutions, 9 par cellule encodage × objectif)
- **C1, généralisation sans position absolue** : pour au moins un des encodages REL ou NOPE et pour au moins un objectif, la généralisation est atteinte dans ≥ 7/9 exécutions, avec au moins 2/3 dans chaque monde.
- **C2, rôle de la position absolue** : pour chaque objectif, la proportion de généralisation de l'encodage retenu en C1 dépasse celle d'ABS d'au moins 0,5.
- **C3, liaison associative** : dans la cellule retenue, pour ≥ 7/9 exécutions :
  - à np 4, permuter l'ordre des paires laisse la réponse inchangée (≥ 0,95) ;
  - échanger les valeurs de deux paires fait suivre la réponse (≥ 0,95).
- **C4, longueur du contexte** : dans la cellule retenue, l'ajout de 16 et de 24 intercalaires avant la requête (np 3) donne ≥ 0,90 dans ≥ 7/9 exécutions.

### Analyses secondaires (rapportées, non décisives)
- **Conditionnelle** : proportion de généralisation parmi les exécutions ayant atteint la maîtrise stable. Elle est rapportée **à côté** de la proportion inconditionnelle, jamais à sa place.
- **Contribution de l'objectif** : M3 − M0, par encodage, sur le temps de maîtrise et sur la proportion de généralisation.
- **Facteurs** : positions absolues inédites (décalage 8–64, longueur inchangée), distance clé–valeur (1, 2, 4 intercalaires), distracteurs (1–3), np 6–8 décalés de 16, et permutation à np 7. Ces facteurs sont descriptifs.
  - **Note a priori** : REL et NOPE sont par construction invariants au décalage. Pour eux, le test « positions inédites » vérifie l'implémentation, pas une compétence.
  - La distance clé–valeur et les distracteurs changent la structure relative et peuvent échouer avec REL. C'est attendu et informatif.

## Décision (§2 de la directive)
- Si C1, C3 et C4 sont satisfaits, S1 est considéré **maîtrisé et généralisé** pour l'encodage retenu. Un protocole **nouveau** S2–S5 est alors préparé, non lancé, avec ses propres critères justifiés par les propriétés nécessaires à la composition. Les critères S1 antérieurs (MLC-S, MLC-S1) ne sont pas modifiés.
- Sinon, S2–S5 restent fermés.

## Limites déclarées
- Les objectifs intermédiaires de M3 sont choisis par le concepteur.
- Le budget est appris sur le monde 0 et la graine 1 seulement.
- Les mondes F1–F3 sont trois formats artificiels d'une même tâche.
