# Rapport V18 — C5a″ (validité fonctionnelle, désaccord, rétention, induction alternative)

Préenregistrement `PREREGISTRATION_V18_C5APP.md`, hachages `freeze-c5app.txt` (deux correctifs de script consignés : `KeyError` sur registres vides, aucun critère modifié). Graines confirmatoires : eq 901–924, and 951–962, ctx 971–982 ; sorties `c5app-analysis.txt`. Monde minimal, états construits ; aucune exploration autonome, planification épistémique (C5b) ni cogd (C5d) n'est évaluée.

## Verdict : PASSAGE À C5b NON ATTEINT. Cette direction s'arrête ; bilan transversal : `../BILAN_V12_V18.md`.
Références non satisfaites : conservation ≥ 0,80 et top-1 ≥ 0,60 **pour la même condition** (R0/D2 : 0,556 et 0,536 ; R2/D2 : 0,917 et 0,493). Satisfaits : génération (moteur 0,944), AUC (0,765), gain sur le hasard, abstention (fausses annonces, rappel, top-1 conditionnel), fuite, invariances.

| Critère préenregistré | Résultat | Verdict |
|---|---|---|
| A1 meilleur(D1,D2) − D0 ≥ +0,15 | D2 − D0 = +0,017 [0,006 ; 0,028] ; D1 − D0 = 0,000 | non atteint |
| B1 R1 − R0 (troncature) ≥ +0,20 | +0,389 [0,222 ; 0,556] | atteint |
| B2 R2 ≥ 0,80, R2 − R0 ≥ +0,15, mémoire ≤ 3×R0 | 0,917 ; +0,361 [0,194 ; 0,528] ; ×1,96 | atteint |
| V1 espace exhaustif VS ≥ 0,90 et VS − moteur ≥ +0,20 | 0,958 / 1,000 ; VS − moteur = +0,028 [0,000 ; 0,083] | non atteint (moteur ≈ VS) |
| V2 top-1 VS − R0 ≥ +0,15 | +0,006 [−0,120 ; 0,142] | non atteint |
| R9′ S1 (VS vide) : ctx ≥ 0,50 ; eq+and ≤ 0,20 | ctx 0,000 ; eq 0,042 | non atteint |

## Réponses
1. **Le seuil binaire neutralise-t-il les bonnes hypothèses ?** Rarement : 2,8 % des mondes (corps correct conservé mais prédiction binaire fausse). L'effet C5a′ « génération 0,44 » était essentiellement un artefact du critère binaire dans le **calcul de la génération** (moteur par corps : 0,944 ; binaire : 0,50–0,67), pas une perte de la bonne règle. À ne pas comparer aux taux de C5a (famille) ni de C5a′ (binaire).
2. **Applicabilité/conséquence ?** La distinction rend la correction fonctionnelle mesurable correctement ; elle ne change presque pas la sélection (D1 = D0).
3. **Désaccord probabiliste ?** Non : D2 − D0 = +0,017 (statistiquement non nul, négligeable). Le choix de la mesure n'est pas le facteur limitant.
4. **La troncature explique-t-elle la mauvaise conservation ?** Oui : R0 0,556 → R1 0,944 → R2 0,917. Dépend de T pour R0 (col 0,75 ; shpr 0,50 ; ori 0,25), non pour R2 (1,0 / 0,88 / 0,88).
5. **Rétention adaptative à coût raisonnable ?** Oui : R2 = 16,7 familles / 37 modèles / 40 ko (×1,96 mémoire de R0) contre 66,9 familles / 109 modèles / 119 ko pour le registre complet (explosion modérée à cette échelle).
6. **Reconnaissance de l'insuffisance ?** Non : le signal « aucune règle cohérente » ne se déclenche pas sur ctx (0/12) car des règles de ≤ 3 littéraux avec constantes couvrent ≥ 80 % de ~7 positifs ; le hold-out de C5a′ échoue aussi. L'agent ne signale pas qu'il lui manque la bonne famille (sans prétendre en connaître la cause).
7. **Mécanisme alternatif ?** L'espace de versions exhaustif borné ne fait pas mieux : génération 0,958 (vs 0,944), top-1 identique (+0,006) ; il enumère 3 089 règles cohérentes en moyenne (explosion de multiplicité) à 444 k évaluations contre 77 k. Dans ces mondes minimaux, la **génération n'est pas limitée par l'algorithme** : tous les deux trouvent la règle, ce qui réfute l'explication « le moteur ne génère pas » de C5a′.
8. **Conserver, modifier ou remplacer ?** Voir le bilan : pas de remplacement justifié par ces données ; modification ciblée de la rétention (R2) justifiée ; le goulot restant est la **sélection d'expérience sous dilution de plausibilité** et l'**absence de signal d'insuffisance**.
9. **Critères de passage à C5b ?** Non satisfaits.

## Chaîne de capacités (§8, eq ; chaque étape indépendante)
Existence exhaustive 0,958 ; génération 0,958 ; conservation R0 0,500 / R1 0,958 / R2 0,917 ; divergence visible 0,875 ; intervention disponible 1,000 ; sélection > 0 : 0,833. **Première étape faible : conservation sous R0 (0,50).** Avec R2 (conservation 0,92), la sélection devient le goulot : top-1 0,49 (conditionnel à la présence : 0,535 ; R0 conditionnel 0,867 est biaisé par sélection : seules les instances faciles sont conservées).

## Lampe (§9, pilotes uniquement : `conj-posthoc.txt`)
Les clics de lampe produisent un changement local donc des positifs : 4–6 des 7–13 positifs sont des clics de lampe, aucune règle ne couvre 80 % des positifs (0 règle cohérente). En ignorant les clics de lampe (instrument), 93–2 532 règles cohérentes existent mais **aucune n'est fonctionnellement correcte** (le corps exact exige la précondition `zR` en plus de l'égalité et de la zone de main, avec 3–7 positifs seulement : identifiabilité faible). Causes : **étiquette poolée (mélange de réponses, comme C3)** puis insuffisance de données/profondeur. Statut : exclu du périmètre primaire pour cause de non-identifiabilité à cette échelle, **non pour une impossibilité de langage établie**.

## Limites
Monde minimal, 3 structures, 48 mondes, états construits ; θ d'abstention sur 24 mondes de développement ; pseudo-poids non calibrés ; la meilleure condition (R0/D2) est choisie sur le top-1 uniquement, ce qui conduit à une condition à faible conservation ; aucune condition ne cumule conservation ≥ 0,80 et top-1 ≥ 0,60. Toutes les graines de ce rapport deviennent diagnostiques.
