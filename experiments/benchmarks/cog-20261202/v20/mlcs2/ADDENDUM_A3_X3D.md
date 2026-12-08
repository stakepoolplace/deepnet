# MLC-S2 — Addendum A3 : variante X3D (supervision d'identification décroissante) — 2026-12-07 (soir)
Déclaré **après** lecture des pilotes D9 de l'addendum A2 et **avant** toute exécution de X3D. **Préparé, non lancé.**

## Motif
Les pilotes A2 sur D9 (REL, M0, 4 000 maj., monde 0, graine 1) montrent :
- X3 (annotation privilégiée de la transformation) fait démarrer l'apprentissage de l'identification : exactitude standard non appariée 0,809 à 4 000 ;
- X4 (conséquences observables) le fait aussi, plus lentement : 0,574 ;
- X0 reste ≤ 0,265.

Le critère de 0,90 n'est atteint par aucune condition. La consigne demande une variante où l'aide est réduite ou remplacée par un objectif générique.

## Condition X3D
- Identique à X3 (tête `auxM`, 12 classes, position de chaque fonction de la requête), mais avec un poids **décroissant** : w = 0,5 × max(0, 1 − 2·f), f étant la fraction du budget écoulée.
- L'aide est donc **nulle après 50 % du budget**. Le reste de l'entraînement utilise uniquement M0.
- Code : `MlcS2`, `xmode=X3D` ; contrôle « X3D : aide présente au début, nulle après 50 % » dans `selftest-mlcs2-A2.txt` (38/38). X0–X5 restent inchangés.
- Question : la compétence d'identification amorcée par l'annotation **se maintient-elle et progresse-t-elle** une fois l'aide retirée ? On mesure l'exactitude standard non appariée à 50 % du budget (fin de l'aide) puis au plafond.

## Exécution prévue (non lancée)
- `pX_D9_X3D REL M0 0 D9 0 1 4000 dev 1000 X3D` : un pilote, monde 0, graine 1, plafond 4 000.
- Les classes distantes `C:\gw01run\tmp\mlcs2x` ne contiennent pas X3D. Il faut recompiler depuis les sources actuelles avant tout lancement.
- **Limite connue.** Avec X3, l'exactitude n'a décollé qu'après environ 2 250 maj. Au plafond de 4 000, l'aide de X3D s'éteint à 2 000, donc avant ce décollage : un échec de X3D à 4 000 ne serait pas informatif sur le maintien. Un budget plus long (par exemple 8 000, aide nulle à 4 000) dépasse le plafond des pilotes et **demande une décision de l'utilisateur**.

## Variantes non implémentées, à décider
- X3→X4 : aide privilégiée remplacée progressivement par l'objectif observable.
- X4 avec un budget plus long : courbe encore croissante à 4 000.
- X3D/X4 sur S12 (S2 avec récupération).
- X6 (CUMX, déjà codé).

Aucune ne sera lancée sans nouvelle consigne. Pas de campagne à 24 000 ; S3–S5 restent fermées.
