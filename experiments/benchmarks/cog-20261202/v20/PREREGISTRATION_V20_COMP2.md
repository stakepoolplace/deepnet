# V20 — Préenregistrement : diagnostic élémentaire, budget vs représentation, première architecture conceptuelle minimale (CNet)

Indépendant des préenregistrements précédents (conservés, y compris les verdicts de non-évaluabilité). Rédigé et figé (`freeze-comp2.txt`) AVANT les entraînements de ce protocole. Code : `RelComp2.java` (+ `RelComp`, `RelLayout.Net`) ; autotests `selftest-relcomp2.txt` (la première exécution `selftest-relcomp2-run1-apply-desequilibre.txt` avait 1 échec : cible APPLY déséquilibrée ; générateur corrigé avant tout entraînement). Partitions de développement D1, D2 uniquement ; C1–C4 refusées par le programme. Jeux ARC-AGI-3 réservés, test réservé, cogd non touchés. Aucune confirmation. Aucun commit ni push.

## 1. Phase 1 — Diagnostics élémentaires (Transformer plat 3 couches, d=64 ; 100 000 exemples frais ; graines 1–2 ; sans modifier l'instrument principal)
IDENT (lire la valeur d'une propriété désignée d'un objet ; chance 0,10) ; CMP0 (LT0·ID seul : comparaison de valeurs) ; LT_ID, SUC_ID (3 relations LT / 3 relations SUC, ID seul) ; REL_ID (6 relations, ID seul) ; OP_LT0 et OP_SUC0 (une relation × {ID, NEG, SWP}) ; APPLY (opération appliquée à des bits de relation déjà calculés ρ, ρ' ; la relation brute n'est pas fournie). L'apprentissage conjoint relations × opérations est l'instrument principal (condition A de la phase 2).
Lecture par tâche (fixée avant) : **maîtrisée** si exactitude ≥ 0,95 (IDENT ≥ 0,95) et chaque cellule/opération ≥ 0,90 dans ≥ 1 graine sur 2 ; **partielle** si globale ∈ [0,60 ; 0,95[ (IDENT ∈ [0,30 ; 0,95[) ; **non apprise** sinon. Diagnostic, non confirmatoire.
Mise en garde : la réussite d'une tâche élémentaire n'établit pas que la représentation est utilisée comme telle ; le rôle causal est testé par transplantation (§4), seulement pour les modèles évaluables.

## 2. Phase 2 — Budget, exemples uniques, mises à jour, embedding partagé (D1 et D2)
Instrument principal, mêmes seuils d'évaluabilité (par exécution : TRAIN ≥ 0,97, IID ≥ 0,95, CF_IID ≥ 0,90, TRAIN − IID ≤ 0,03 ; partition évaluable si ≥ 2 graines sur 3 le sont). Flat 3 couches d=64 (118 917 paramètres), lot 8, lr 2e-3 cosinus. Une « mise à jour » = un pas d'optimisation ; mises à jour = exemples/8 ; les exemples sont tirés dans un pool fini d'instances **uniques** par cellule d'entraînement (12 cellules).
| Condition | exemples vus | mises à jour | pool/cellule (uniques totaux) | embedding | partitions × graines |
|---|---|---|---|---|---|
| A (existante : comp/D*_s*_r0) | 150 000 | 18 750 | 4 000 (48 000) | non partagé | D1, D2 × 3 |
| B_rep | 450 000 | 56 250 | 4 000 (48 000) | non partagé | D1 × 2 |
| B_mid | 450 000 | 56 250 | 12 000 (144 000) | non partagé | D1 × 2 |
| B_uni | 450 000 | 56 250 | 37 500 (450 000, aucun doublon) | non partagé | D1, D2 × 3 |
| D | 150 000 | 18 750 | 4 000 | **partagé** | D1, D2 × 3 |
Séparation : mises à jour égales (B_rep, B_mid, B_uni) → effet du nombre d'exemples uniques ; A vs B_rep → effet de mises à jour (uniques égaux) ; D vs A → effet du biais inductif (budget égal). Paramètres et calcul identiques entre A, B*, D (le partage n'ajoute ni ne retire de paramètre : les lignes d'embedding de valeur des propriétés 1–2 deviennent inutilisées ; consigné).
Embedding partagé = **biais inductif explicite** : les jetons de valeur sont ramenés à l'embedding de la propriété 0 (la position fixe indique la propriété) ; ce n'est pas une abstraction découverte.
**Conditions conditionnelles (non lancées ici sauf déclenchement)** : C (750 000 exemples uniques, pool 62 500) lancée ssi la moyenne de TRAIN(B_uni) − TRAIN(A) ≥ 0,10 sur les deux partitions et B_uni non évaluable ; E (partagé, 450 000 uniques) lancée ssi TRAIN(D) − TRAIN(A) ≥ 0,10 sur les deux partitions et D non évaluable. Chaque déclenchement : 2 graines × 2 partitions. Sinon non lancées (consigné).
Contraste « séparé » : min des graines de la condition la plus haute − max de l'autre ≥ 0,05.

## 3. Phase 3 — Première architecture conceptuelle minimale (CNet), budgets comparables
CNet (118 597 paramètres, comparable au plat 118 917 ; flat5 108 309) : encodeur de tokens (embedding + position + 1 couche d'auto-attention bidirectionnelle) ; regroupement appris différentiable (K=4 requêtes apprises indépendantes du contenu, cross-attention de type PMA sur les tokens, plus un identifiant d'unité appris) ; espace latent de K unités + une unité-réponse ; Transformer à 2 couches sur K+1 unités ; tête linéaire sur l'unité-réponse. Sortie : OK/FAIL. Aucune relation, opération ni frontière n'est donnée au regroupement dans la condition `learn`.
Bras (même partition, mêmes graines, **450 000 exemples, pool 37 500/cellule**, non partagé) : `flat` (= B_uni, référence) ; **flat5** (5 couches d=48 : profondeur supplémentaire à paramètres égaux) ; **cnL4** (regroupement appris, K=4) ; **cnL10** (regroupement appris, K=10 : sans compression de longueur) ; **cnR4** (partition fixe aléatoire de mêmes tailles 1,1,3,3 : compression et réduction de longueur sans structure) ; **cnI4** (partition structurelle fournie {REL},{OP},{x},{y} : **contrôle diagnostique à regroupement imposé**, prédisposition explicite).
Calcul : le plat traite 10 jetons (3 couches) ; CNet : 10 jetons (1 couche) puis 5 unités (2 couches) — calcul inférieur ; consigné, non égalisé (flat5 sert de contrôle de profondeur à paramètres égaux).
Contrastes (descriptifs, critère de séparation §2) : regroupement appris = cnL4 vs cnR4 ; compression = cnL4 vs cnL10, cnR4 vs flat ; profondeur = flat5 vs flat ; réduction de longueur = cnR4 vs flat ; structure fournie = cnI4 vs cnL4 ; réutilisation des représentations = transplantation (§4), non un contraste d'exactitude.
Une architecture conceptuelle qui atteint le seuil IID quand le plat échoue est un résultat **exploratoire** ; elle ne démontre pas l'émergence de concepts. Une lecture de composition n'est faite que pour les exécutions évaluables, avec les critères : COMP ≥ 0,90 et CF_COMP ≥ 0,80, et transplantation (§4) satisfaite ; sinon rapportée sans verdict.
Analyse du regroupement (descriptive) : masse d'attention de chaque unité sur les groupes {cue}, {REL}, {OP}, {x}, {y}.

## 4. Intervention causale : transplantation d'opération
Pour les cellules tenues à part (r, o) : cible = (r, ID, x, y) avec oracle(r,o) ≠ oracle(r,ID) ; donneur = (r', o, ·) avec r' ≠ r et (r', o) vue ; on remplace, à chaque site (flat : sortie de chaque couche, position OP ; CNet : chaque unité), la représentation de la cible par celle du donneur. Mesures : (i) suivi du donneur = sortie égale à oracle(r, o, x, y) ; (ii) contrôle : donneur d'opération ID → la sortie doit rester oracle(r, ID, x, y). **Transplantation satisfaite** ssi, sur une exécution évaluable, il existe un site avec (i) ≥ 0,70 et (ii) ≥ 0,90. Sans modèle évaluable, ces valeurs sont rapportées mais non interprétées. Une valeur élevée montre un rôle causal de la représentation à ce site, pas qu'elle est un « concept ».

## 5. Hors périmètre / suspendus
Confirmation sur C1–C4 ; A2–A7 (phase 4, préparation seulement) ; R-B, R-C ; E/ICL-01b/ICL-02/LAT-01 principal ; toute extension de budget non déclenchée ci-dessus.
