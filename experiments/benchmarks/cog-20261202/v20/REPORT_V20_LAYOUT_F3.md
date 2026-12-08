# V20 — Distance/disposition de R-B, réplication du signal F3, composition, architecture (diagnostic, ≤ 3 graines)

Critères : `PREREGISTRATION_V20_LAYOUT_F3.md` (sha256 `freeze-layout-f3.txt`, figé avant exécution). Code : `RelLayout.java` (RelFact inchangé). Sorties : `layout/`, `f3rep/` (+ `*.f3eval.txt`), `selftest-rellayout.txt`. Aucun commit ni push. R-C, vingt entraînements confirmatoires, E, ICL-01b, ICL-02, LAT-01 principal non lancés ; ARC réservés, split de test du générateur, cogd non touchés.

## 0. Conservation et rappels
Résultats antérieurs conservés. Consigné : l'hypothèse « efficacité d'échantillonnage » n'est plus soutenue ; R1 simple maîtrisé (périmètre testé) ; R1 complet au hasard ; R-B sans gain dans le pilote ; pilote latent sans bénéfice ; signal F3 du mélange initialement sur une seule initialisation (voir §2). L'échec de R-B ne réfute pas l'attention hiérarchique générale, qui n'est pas validée.
**Défaut de code découvert (pilote R-B de RelFact, conservé tel quel)** : le jeton OBJ du premier objet n'était pas encodé (`i >= 6`) ; le pilote R-B antérieur était donc un test partiel. Corrigé dans `RelLayout` (autotest : dépendance vérifiée).

## 1. Test de distance et de disposition — **NON ÉVALUABLE**
F1, 3 graines × 5 architectures (flat, objB, pad, objRand, rel), 100 000 exemples ; F4 diagnostic 1 graine. Variations simultanées : N∈{2,3,4}, positions ordonnées de x/y, permutation des propriétés, masque début/fin ; tenus à part : NL, ND, LONG, DISTR, PPNEW, MPNEW, AGREE.
| F1 (moy. 3 graines) | SEEN | SEEN sonde | S : exactitude moy. | S : sonde moy. | AGREE |
|---|---|---|---|---|---|
| flat | 0,605 | 0,07 | 0,534 | ≤ 0,07 | 0,73 |
| objB | 0,594 | 0,02 | 0,530 | ≈ 0,01 | 0,82 |
| pad | 0,604 | 0,04 | 0,530 | ≈ 0,04 | 0,69 |
| objRand | 0,629 | 0,05 | 0,538 | ≈ 0,03 | 0,74 |
| rel | 0,628 | 0,20 | 0,545 | ≈ 0,10 | 0,91 |
Aucune architecture n'atteint le critère d'évaluabilité (SEEN ≥ 0,90, sonde ≥ 0,60) : aucune n'a appris la tâche à dispositions variables en 100 000 exemples (le F1 à disposition fixe était appris en 50 000). Les ensembles structurels sont à 0,50–0,55. F4 (1 graine) : SEEN 0,60–0,73, structurel ≈ 0,55, même image.
**Verdict préenregistré : non évaluable pour toutes les architectures — ni succès ni échec de R-B.** Le critère de bénéfice (+0,10 exactitude et sonde, 3 graines) n'est pas atteint, mais faute d'apprentissage, il n'établit rien sur la généralisation de distance. Observations descriptives non préenregistrées comme critères : rel (positions relatives) a la meilleure sonde et la meilleure cohérence sous permutation (AGREE 0,91), objB un AGREE plus élevé que flat/pad (0,82 contre 0,69–0,73), objRand 0,74 — écarts sur de l'apprentissage non abouti, non interprétables. Cause probable (non testée) : cinq axes de variation simultanés à budget borné ; pas d'extension du budget lancée (règle « pas d'extension automatique »). **Clôture de cette implémentation (R-B, regroupement par jeton d'objet) : bilan non concluant, pas de R-C.** Toute suite requiert une hypothèse nouvelle et un préenregistrement (p. ex. variation d'un seul axe, ou budget plus grand, décision de l'utilisateur).

## 2. Réplication du signal F3 (flat, 3 graines)
F3 (n=500) ; entre parenthèses : sonde de masque / quad (mêmes x,y, masque × polarité, quatre réponses) / combinaisons inédites.
| Condition (F3 propre ; exemples ; pas) | F3 par graine | moyenne | sonde masque (moy.) | quad (moy.) | combos (moy.) |
|---|---|---|---|---|---|
| ISO50 (50k ; 50k ; 6 250) | 0,58 / 0,74 / 0,69 | 0,670 | 0,31 | 0,13 | 0,63 |
| ISO150 (150k ; 150k ; 18 750) | 0,62 / 0,98 / 0,84 | 0,812 | 0,55 | 0,45 | 0,76 |
| MIX3 F1+F4+F3 (50k ; 150k ; 18 750) | 0,94 / 0,94 / 0,96 | **0,947** | 0,88 | 0,68 | 0,89 |
| MIXNEG F3+F6+F7 (50k ; 150k) | 0,56 / 0,66 / 0,76 | 0,658 | 0,33 | 0,11 | 0,63 |
| DIV F3+2×R2 (50k ; 150k) | 0,52 / 0,52 / 0,50 | 0,512 | 0,07 | 0,00 | 0,50 |
| MIX5 F1+F4+F3+F6+F7 (50k ; 250k ; 31 250) | 0,91 (s1, existant) / 0,77 / 0,77 | 0,816 | 0,68 | 0,41 | 0,75 |
Critère préenregistré (min d'une condition − max de l'autre ≥ 0,05 + non-dégradation des sondes) :
- MIX3 > DIV : séparé (+0,42) ; MIX3 > ISO50 : séparé (+0,20) ; MIX3 > MIXNEG : séparé (+0,19).
- **MIX3 > ISO150 : non séparé** (min MIX3 0,942 ; max ISO150 0,980 : une graine isolée atteint 0,98). ISO150 vs ISO50 : non séparé non plus (0,62 contre 0,74 de max ISO50).
- MIX3 vs MIX5 : non séparé (0,942 contre 0,906).
**Lecture préenregistrée : « enrichissement entre tâches relationnelles » non conclu au sens strict (il manquait la séparation d'avec ISO150) ; effet de quantité non démontré ; diversité sans pertinence (DIV) infirmée (DIV ≈ hasard, pire qu'ISO50 : R2 non apprise interfère) ; polarité seule (MIXNEG) sans aide.** Descriptivement (non critère) : MIX3 atteint 0,94–0,96 dans les 3 graines avec le tiers d'exemples F3 d'ISO150, dont la dispersion est grande (0,62–0,98), et améliore aussi la sonde quad (0,68 contre 0,45) ; l'aide semble venir des tâches d'égalité simples (F1, F4) plutôt que de l'exposition à la polarité ; ajouter F6/F7 (MIX5) n'améliore pas, voire dégrade. Le signal initial (F3 0,90 en MIX5 s1) ne se réplique pas en MIX5 (0,77 aux graines 2–3) mais MIX3 le dépasse. Limites : 3 graines, forte variance entre initialisations, MIX3 et MIX5 diffèrent aussi par la longueur d'entraînement ; DIV n'est pas un contrôle de pure diversité.

## 3. Composition d'opérations et note d'architecture (sans entraînement)
`PROPOSAL_V20_COMPOSITION.md` : instrument relation × opération (6 relations, ID/NEG/SWP, cellules tenues à part L1–L4, contrôles de mémorisation, sondes contrefactuelles, critères proposés). `NOTE_V20_ARCHITECTURE_HIERARCHIQUE.md` : mécanismes A–F, ce qu'un Transformer classique fait déjà, apport réel, mesures de réutilisabilité/généralisation/composition ; une unité vectorielle n'est pas un concept par défaut. Rien n'est lancé.

## 4. Bilan architectural de cette étape
1. R-B (regroupement par jeton d'objet) : aucune preuve de bénéfice (pilote partiel + test de disposition non évaluable) ; clôturé sans réfuter C–F.
2. L'obstacle observé est l'apprentissage lui-même dès que la disposition varie (SEEN 0,6) : la plate n'a pas de robustesse de disposition à budget borné.
3. Seul signal positif : l'apprentissage mélangé F1+F4+F3 stabilise F3 (0,94–0,96) — non séparé du budget F3 triple (ISO150), indicatif, 3 graines.
4. Prochaine étape, au choix de l'utilisateur et avec une hypothèse nouvelle : (a) l'instrument de composition ; (b) un test de disposition à un seul axe de variation ; (c) rien.
