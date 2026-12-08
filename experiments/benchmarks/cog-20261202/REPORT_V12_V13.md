# Rapport v12 / v13 — construction de concepts et exploitation (2 décembre 2026)
Rien n'est commité ni poussé. Seuils, jeux et mécanismes non modifiés après mesure. Détails : AUDIT_*.md, ANALYSIS_ERRORS.md, ANALYSIS_CONCEPTS.md, `docs/ARC3_V12/V13_PREREGISTRATION_*`.

## Résultats préenregistrés v12 (COG, validation)
H1, H2, H3, H5, H7 réfutées ; H4 réfutée (ratio 1,00, défaut de conception : B/C n'influencent pas la décision) ; complément non préenregistré avec D : ratio 0,96, IC [−125 ; +75], pas d'effet ; H6 non mesurée. 
H8 (non-régression ARC dev) **confirmée** : générés 4,028 niveaux (v12-d) contre 4,044 (v9), ratio 0,996 ; réels 1,267 contre 1,250 (1,01) ; seuil 0,95.

## Diagnostic de l'écart dev 99,8 % / validation ~72 %
Changement de famille (EXCH : état non monotone = 83 % des erreurs ; le dev n'a ni EXCH ni ORDER), pas surapprentissage. Causes : activation traitée en historique (37 %), attribution causale par leurres (30 %), sur-abstraction (24 %), perception 0 %. Le langage des schémas ne peut pas exprimer l'égalité d'attribut ; aucune découverte de conditions de validité ; 26 % de schémas exacts.

## Expérience v13 (oracle + plan guidé), 325 parties
Actions/niveau : A 26,3 ; D 26,2 ; D-oracle 23,9 (IC Do−A [−3,4 ; −1,6]) ; X 25,0 (IC [−2,2 ; −0,6]) ; X-oracle 26,6 (IC [−0,5 ; +1,0]). Niveaux/partie 5 partout.
H-a, H-b, H-c réfutées ; H-e confirmée. **H-d réfutée : précision du X-oracle 0,72 (2416/3356) < 0,95 → l'expérience est INVALIDE** pour trancher qualité vs exploitation. Plans déclenchés : 1844 (oracle), 664 (appris), donc le mécanisme agit.
Aucune conclusion causale n'est tirée sur le goulot. Constats descriptifs seulement : les gains sont petits (−9 % D-oracle, −5 % X) et X-oracle n'améliore pas A.

## Pourquoi l'oracle n'est pas exact (hypothèse, non vérifiée)
Précision par environnement 0,60–0,84. Le fichier oracle est écrit sur des hashs de forme et d'attributs : plusieurs clés/portes partagent le même hash (taille/forme), donc un schéma instance « objet de hash h → objet de hash h' » est ambigu entre modules ; le store se fusionne aussi avec des schémas appris, qui restent faux à 47 % de fondations. Je n'ai pas isolé la part de chaque cause.

## Principal déficit et prochaine expérience minimale (à préenregistrer avant exécution)
Déficit : on ne peut pas encore dire si l'exploitation ou la qualité limite, car l'oracle n'est pas exact. Prochaine expérience : (1) construire un oracle exact au niveau de l'objet (instance, par position et niveau, vérifié à 100 % par exécution du générateur avant toute partie) ; (2) mêmes conditions A/Do/Xo sur cogd-* (corrigé : clés consommées, pénalités) ; (3) test de contrôle H-d avant lecture des résultats ; seuils identiques à v13. Pas encore rédigée en préenregistrement formel, parce que ça demande ton accord sur le passage à cogd-*.

## Limites
Phases 1–4 non terminées : pas de composition de concepts, pas d'égalité d'attribut, pas de conditions de validité, pas de causalité par intervention. Pas de passage à la phase 5 ni à ARC-AGI-3. Pas de correspondance cerveau revendiquée.
