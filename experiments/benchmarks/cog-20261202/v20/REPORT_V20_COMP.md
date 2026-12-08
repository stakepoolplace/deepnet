# V20 — Instrument de composition relation × opération : validation (Phase 1) et référence plate exploratoire (Phase 2)

Critères : `PREREGISTRATION_V20_COMP.md` (sha256 `freeze-comp.txt`, figé avant tout entraînement). Code : `RelComp.java`. Audit : `selftest-relcomp.txt` (34/34 ; la première exécution `selftest-relcomp-run1-seuil-nuisance-fixe.txt` échouait 1/34 sur un seuil d'audit mal conçu — comparaisons multiples — corrigé avant tout entraînement, générateur inchangé). Sorties : `comp/`. Protocole des briques conceptuelles : `PROTOCOL_V20_COMP_ARCHITECTURES.md`. Aucun commit ni push ; R-B, R-C et confirmatoires non relancés ; ARC réservés, test réservé, cogd non touchés ; partitions confirmatoires C1–C4 jamais évaluées.

## 1. Phase 1 — instrument validé
6 relations asymétriques (LT_p, SUC_p) × 3 opérations (ID, NEG, SWP) ; 6 partitions équilibrées (C1–C4 confirmatoires, D1–D2 développement) avec 6 cellules tenues à part chacune (une par relation, ID jamais) ; génération constructive ; oracle compositionnel testé sur cas écrits à la main et sur 18×20 000 instances ; équilibre par cellule/relation/opération (≤ 0,011 / 0,0035) ; nuisances indépendantes de l'étiquette (z max 3,3 < 4,0) ; exclusion des cellules tenues à part de l'entraînement ; pools d'entraînement disjoints des instances IID ; sondes contrefactuelles valides ; renommage aller-retour.
Références sur COMP (cellules tenues à part), identiques sur les 6 partitions : oracle 1,00 ; régression logistique à poids d'opération partagés (relation fournie) 1,00 → **instrument résoluble par composition** ; mémoriseur par cellule 0,50 ; Bayes naïf sur jetons 0,50–0,51 ; « vue par relation » 0,17–0,32 ; oracle sans opération 0,09–0,15 ; oracle sans relation 0,49–0,50. Aucun prédicteur non compositionnel ne dépasse 0,51 : pas de fuite statistique exploitable ; un raccourci « relation seule » produit des scores **inférieurs** au hasard.
**Limites de l'instrument** : disposition fixe (ne teste pas le regroupement), une seule opération par exemple (pas de chaînes), valeurs inédites exclues (ordre non apprenable), seulement 6 relations × 3 opérations (une opération vue sur 3 relations), relations ordinales/successeur d'un seul attribut.

## 2. Phase 2 — Transformer plat (exploratoire, D1/D2, 3 graines, 150 000 exemples, pool 4 000 par cellule)
| Run | TRAIN | IID | CF_IID | COMP | CF_COMP |
|---|---|---|---|---|---|
| D1 s1 | 0,581 | 0,575 | 0,25 | 0,483 | 0,21 |
| D1 s2 | 0,680 | 0,683 | 0,56 | 0,499 | 0,42 |
| D1 s3 | 0,610 | 0,605 | 0,46 | 0,498 | 0,38 |
| D2 s1 | 0,717 | 0,713 | 0,56 | 0,536 | 0,42 |
| D2 s2 | 0,616 | 0,612 | 0,40 | 0,534 | 0,30 |
| D2 s3 | 0,540 | 0,532 | 0,32 | 0,510 | 0,36 |
Seuil d'évaluabilité (TRAIN ≥ 0,97, IID ≥ 0,95, CF_IID ≥ 0,90) : **atteint par 0/6 entraînements → non évaluable pour D1 et D2**. COMP (0,48–0,54) n'est pas interprété. TRAIN ≈ IID : pas de mémorisation, mais sous-apprentissage ; la courbe de D1 s1 est encore ascendante à 150k (0,50 → 0,58). Le Transformer plat d=64 n'apprend pas les cellules d'entraînement avec ce budget : les 12 cellules d'entraînement (3 relations ordinales + 3 successeur, chaque valeur avec un embedding propre à la propriété) demandent plus que 150k exemples ; la sonde contrefactuelle croît lentement (0 → 0,25–0,56).
Conséquence préenregistrée : pas de lecture compositionnelle, pas de confirmation sur C1–C4. Aucun changement de budget, de pool ou d'instrument d'après ce résultat sans nouvel erratum + préenregistrement.

## 3. Ce que le protocole permet de tester
- Il teste, à IID atteint, si une opération est apprise comme transformation séparable (COMP, CF_COMP, par cellule et par partition) avec des références qui excluent mémorisation et raccourcis.
- Il ne teste pas le regroupement dynamique, la prédiction multi-niveaux, la récursion : extensions de l'instrument requises (voir PROTOCOL_V20_COMP_ARCHITECTURES.md §0).
- Aujourd'hui, même la référence plate n'atteint pas l'évaluabilité : toute comparaison d'architecture serait prématurée.

## 4. Options (décision de l'utilisateur ; chacune nécessite un erratum/préenregistrement)
(a) Faciliter l'apprentissage élémentaire sans changer la logique de composition : p. ex. budget ×3–5 (450–750k exemples) ou valeurs partagées entre propriétés (embedding de valeur commun, ordre appris une fois) ; à décider avant exécution, seuil d'évaluabilité inchangé ; (b) réduire l'instrument (une seule famille de relations, 3 relations × 3 opérations) — réduit la puissance compositionnelle ; (c) clôturer sur le constat « le Transformer plat ne passe pas le seuil d'évaluabilité à budget borné » et reporter le travail architectural.
