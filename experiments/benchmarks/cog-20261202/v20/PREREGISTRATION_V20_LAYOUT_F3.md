# V20 — Préenregistrement : test de distance/disposition de R-B et réplication du signal F3 (diagnostic)

Rédigé et figé (sha256 dans `freeze-layout-f3.txt`) AVANT toute exécution. Code : `RelLayout.java` (+ `RelFact.java` inchangé). Autotest : `selftest-rellayout.txt`.
Hors périmètre : R-C, vingt entraînements confirmatoires, E, ICL-01b, ICL-02, LAT-01 principal. Jeux ARC-AGI-3 réservés, split de test du générateur et cogd non touchés. Aucun seuil ne sera modifié après observation.

## 0. Rappels à consigner
- L'hypothèse « déficit principalement d'efficacité d'échantillonnage » n'est plus soutenue ; R1 simple (F1) est maîtrisé dans le périmètre testé ; R1 complet (F7) reste au hasard ; R-B n'a apporté aucun gain dans le pilote ; le pilote latent n'a apporté aucun bénéfice ; le signal F3 du mélange repose sur une seule initialisation. L'échec de R-B ne réfute pas l'attention hiérarchique en général, qui n'est pas validée non plus.
- **Défaut découvert dans le code R-B de `RelFact`** (conservé, non réécrit) : le jeton OBJ du *premier* objet n'était pas encodé (test `i >= 6` au lieu de `i >= 4`) ; il restait inerte. Corrigé dans `RelLayout` (autotest : dépendance du premier OBJ vérifiée). Le pilote R-B précédent est donc un test partiel (seul l'OBJ du second objet encodé).

## 1. Test de distance et de disposition (R-B)
Architectures (mêmes données, mêmes pas, même graine de données) : A `flat` ; B `objB` (jeton d'objet appris, regroupement correct, prédisposition documentée) ; C `pad` (jeton inerte, même longueur) ; D `objRand` (même MLP, regroupement erroné) ; E `rel` (référence : sans embedding de position absolu, biais additif relatif ALiBi à pente par couche {0 ; 0,1 ; 0,3}, partagé entre têtes — limite connue : pas de biais par tête). Paramètres : flat/pad 118 917 ; objB/objRand 151 877 ; rel 108 677 (écarts consignés ; pad contrôle la longueur, objRand la capacité).
Tâche : R1 constructive (RelFact.r1, P(ok)=0,50, sans rejet), configurations F1 (masque 1 propriété ; 3 graines 1–3 ; **évaluation principale**) et F4 (masques 1–3 ; 1 graine ; diagnostic). Budget : 100 000 exemples, lot 8, lr 2e-3 cosinus.
Variations à l'entraînement (information fonctionnelle identique : le libellé est une fonction de (x, y, masque) uniquement ; vérifié) : nombre d'objets N ∈ {2,3,4} ; positions ordonnées (i,j) de x et y (ordre x/y inclus) ; remplissages aléatoires ; permutation des propriétés dans chaque objet ∈ {id, (1,2,0), (1,0,2)} (uniforme dans la séquence) ; position du masque ∈ {fin, début} (jeton cue MASKC avant l'étiquette dans tous les cas).
Tenus à part de l'entraînement : N=4 avec paires {0,2}, {1,3} (NL : nouvelles dispositions à longueur connue, distances connues), {0,3} (ND : distance 2 jamais vue, longueur connue) ; N=5,6 (LONG : longueurs supérieures) ; DISTR (N=5,6, x/y adjacents : distracteurs supplémentaires, distance connue) ; PPNEW (permutations {(2,0,1),(0,2,1),(2,1,0)}) ; MPNEW (masque après le premier objet) ; AGREE (cohérence de la prédiction sous permutation des objets, mêmes contenu et masque, deux dispositions vues).
Mesures par ensemble : exactitude (n=400) ; **sonde contrefactuelle de masque jointe** (n=200, mêmes x, y, remplissages, disposition ; masque sur propriété égale → OK, différente → FAIL ; aveugle = 0) ; référence aveugle (F1 0,75 ; F4 0,83).
Ensembles structurels primaires S = {NL, ND, LONG, DISTR} ; PPNEW, MPNEW, AGREE secondaires.
Critères (F1, moyenne sur 3 graines) :
- *Évaluable* pour une architecture : SEEN ≥ 0,90 et SEEN_mask ≥ 0,60 dans ≥ 2 graines sur 3 ; sinon « non évaluable (apprentissage insuffisant) », ni succès ni échec.
- **R-B bénéfice spécifique candidat** ssi (objB − max(flat, pad, objRand)) ≥ +0,10 sur la moyenne des exactitudes de S **et** ≥ +0,10 sur la moyenne des sondes de masque de S, et objB > chacun des trois contrôles sur l'exactitude moyenne de S dans les 3 graines. Sinon : **bilan négatif, clôture de cette implémentation** (pas de R-C, pas de série d'ajustements).
- Une amélioration de l'exactitude sans amélioration de la sonde n'est pas un résultat suffisant.
- Attribution d'un gain éventuel : si pad ou objRand atteignent ≥ objB − 0,05 → pas d'attribution au regroupement correct ; si rel atteint ≥ objB − 0,05 → effet de traitement des positions ; longueur de contexte (pad vs flat), capacité (objRand vs pad), réduction de distance effective (objB vs pad sur NL/ND/LONG), adressage (sondes).
- « Généralisation structurelle » au sens fort (descriptif) : exactitude ≥ 0,80 et sonde jointe ≥ 0,50 sur chaque ensemble de S.
F4 : descriptif, une graine, aucun verdict.

## 2. Réplication du signal F3 en apprentissage conjoint
Évaluation commune (n=500 ; sondes n=250) : F3 (égalité/inégalité), sonde de masque F3, sonde de polarité (« quad » : mêmes x,y, masque sur propriété égale/différente × tag égal/inégal, quatre réponses toutes correctes ; « polE_N » : paire égalité/inégalité sur masque égal), combinaisons inédites, valeurs 10–14, F3 égalité seule, F3 inégalité seule, F1, F4 ; référence aveugle F3 0,755. Architecture flat (RelFact), 3 graines (1–3), nouvelles données par graine.
Conditions : ISO50 (F3, 50 000 ; **modèles existants** fac_F3_s1–3, mêmes poids, réévalués avec la même évaluation) ; ISO150 (F3, 150 000) ; MIX3 (F1,F4,F3 ; 50 000 chacun = 150 000, F3 = 50 000) ; MIXNEG (F3,F6,F7 ; exposition à la polarité 150 000, F3 = 50 000) ; DIV (F3 + 2×R2 ; F3 = 50 000 ; 100 000 exemples d'une tâche non apprise, diversité sans enrichissement relationnel utile) ; MIX5 (F1,F4,F3,F6,F7 ; 250 000, F3 = 50 000 ; graines 2–3, la graine 1 est cur_MIX_s1 existante, évaluée avec la même évaluation) ; ISO150, MIX3, MIXNEG, DIV ont le même nombre d'exemples et de pas (18 750) ; ISO50 en a 6 250 ; MIX5 31 250.
Critère de séparation entre deux conditions A > B : min des 3 graines de A − max des 3 graines de B ≥ 0,05 sur F3 **et** non-dégradation (> −0,05 de la moyenne) de la sonde de masque, de la sonde de polarité quad et des combinaisons inédites.
Lectures préenregistrées :
- *Enrichissement entre tâches relationnelles* : MIX3 séparé de ISO150 **et** de DIV (à nombre d'exemples/pas égaux ; F3 propre : 50k contre 150k).
- *Effet de quantité/pas* : ISO150 séparé de ISO50 et ≥ MIX3 − 0,05.
- *Diversité sans pertinence* : DIV ≥ MIX3 − 0,05.
- *Polarité* : MIXNEG séparé de MIX3 → l'exposition à la polarité (F6/F7) contribue.
- Sinon : non conclusif. Le signal reste indicatif (≤ 3 graines).

## 3. Livrables sans entraînement
`PROPOSAL_V20_COMPOSITION.md` (instrument de composition relation × opération, non exécuté) ; `NOTE_V20_ARCHITECTURE_HIERARCHIQUE.md` (A–F, mesures de réutilisabilité/généralisation/composition) ; `REPORT_V20_LAYOUT_F3.md` (bilan).
