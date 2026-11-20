# Pré-enregistrement — pertinence non compensable, graines multiples, sélection sans fuite

Rédigé le 2026-11-20 AVANT toute modification entraînable de ce protocole. Suite du rapport `GOAL_CONDITIONED_STOP_REPORT.md` (B réussit sur 1 graine sur 3 ; cause non identifiée ; diagnostic : A continue selon un compte global `pending`, et un compteur d'atteignabilité suffit comme oracle). Anciens résultats, seuils (CS1–CS7, R1–R8, etc.) et CEST-15 (0,50, rouge) INCHANGÉS. Le critère scientifique central reste : le modèle poursuit uniquement quand la prochaine relation contribue à atteindre l'objectif, malgré chaînes concurrentes et distracteurs, SANS avoir vu ni distracteur ni chaîne concurrente à l'entraînement.

## 0. Portée et question de la fusion RCRN / CEST
Ce protocole ne fusionne pas les deux modèles. CEST est implémenté comme pipeline séparé (CestModel, CestReasoner) réutilisant les modules du RCRN (encodeur, compositeur, réificateur, graphe, attention) ; le RCRN de base (RcrnModel, RecursiveReasoner) reste distinct. Une fusion invaliderait tous les modèles entraînés ; elle est traitée à part (plan chiffré en fin de rapport) et n'est exécutée que sur confirmation. Les mécanismes étudiés ici vivent dans des modules partagés (moteur de zoom, attention focalisée) : leurs résultats se transfèrent à un modèle fusionné.

## 1. Hypothèses
- **H-P1 (pertinence non compensable)** : dans B, l'a priori de focale borné `log(ρ+ε)`, ε = 10⁻³, laisse le contenu des nœuds hors de portée compenser la structure ; un a priori quasi dur (ε = 10⁻⁹) augmente la proportion de graines qui apprennent l'arrêt relatif à l'objectif.
- **H-P2 (portée globale)** : appliquer ε = 10⁻⁹ à TOUTES les attentions focalisées (clés, opération, contexte, lecture de l'objectif) est nécessaire si une fuite par zMix/objectif subsiste (le diagnostic a montré des voies redondantes dans Z0RW).
- **H-P3 (plafond d'information, diagnostic)** : si le compteur d'atteignabilité (calculé par un parcours de graphe Java) est fourni comme ENTRÉE apprise, la quasi-totalité des graines apprend l'arrêt correct. Ce bras est un PLAFOND de diagnostic (information fournie par du code), pas un concurrent : un échec montrerait que le problème n'est pas l'accès à l'information.
- **H-P4 (référence)** : A (Z0RW) et B (ε = 10⁻³) sur 10 graines : taux de graines réussies attendu ≤ 0,2 pour A, ≤ 0,4 pour B.
- **H-S (sélection sans fuite)** : choisir parmi les 10 graines d'un bras celle qui a le meilleur score sur une validation STRUCTURELLE (distracteurs et chaînes concurrentes, graines ≥ 9 500 000, disjointes de l'entraînement et du test) donne un modèle dont la performance de TEST est ≥ 0,80 dès que le bras compte ≥ 1 graine réussie ; et le score de validation structurelle est corrélé au score de test (Spearman ≥ 0,8 sur les 10 graines).
- **H-C (étude secondaire, plafond guidé par les données)** : un corpus d'entraînement contenant distracteurs et chaînes concurrentes (graines ≥ 9 600 000) rend A et B quasi indifférents à la graine (3 graines).

## 2. Variantes (même corpus physique à une transformation, 24 epochs, n = 500, lot 8, Adam 3e-3, anonymisation 0,5, mêmes graines 1–10)
Aucun paramètre ajouté : ε est une constante, pas un poids ; les nombres de paramètres sont identiques à ceux des modèles comparés.
| bras | architecture | nouveauté |
|---|---|---|
| **A** | Z0RW | référence (graines 1–3 existantes, 4–10 nouvelles) |
| **B** | Z0RW-GA, relEps = 10⁻³ | référence B (idem) |
| **B-H** | Z0RW-GA, **relEps = 10⁻⁹** | a priori de la lecture de l'objectif quasi dur |
| **B-HH** | Z0RW-GA, relEps = focusEps = **10⁻⁹** | idem + clés, opération et contexte |
| **O** | Z0RW, **reachCount** | plafond : le compte `pending` du résumé est remplacé par le nombre de modificateurs non consommés ATTEIGNABLES depuis l'accumulateur par AFTER (parcours Java, comme l'oracle du diagnostic) |
Informations accessibles : identiques sauf O (qui reçoit en plus une entrée calculée par code, signalée comme telle) ; B-H et B-HH ne retirent ni n'ajoutent d'entrée par rapport à B.

## 3. Jeux de test et de validation
- **Test** : banc réservé existant (GoalGenerator, graines 9 400 000+), condition STD, 30 épisodes par cellule (évaluation allégée pour 50 modèles), 10 familles, domaines PHYS et TEMP_NATIVE, longueurs 1–5. Conditions NEWID, TOPO, NEWID_TOPO (30 par cellule) uniquement pour les graines réussies.
- **Validation structurelle** (sélection seulement, jamais utilisée pour entraîner, arrêter ou régler) : mêmes familles G-2..G-8, STD, PHYS et TEMP_NATIVE, longueurs 2 et 3, 20 épisodes par cellule, graines de base 9 500 000 (disjointes du test 9 400 000+ et du corpus secondaire 9 600 000+) ; disjonction par signature vérifiée par un test JUnit.
- Chaque épisode de test est identique pour tous les bras et toutes les graines.

## 4. Définitions et critères
- **Graine réussie (SS)** : sur le banc de TEST, arrêt exact moyen ≥ 0,80 sur G-2, G-3, G-4, G-5, G-7, G-8 (PHYS et TEMP_NATIVE chacun) ET e2e ≥ 0,95 sur G-1 (longueurs 1–5) ET TEMPORAL_RELWORDS S1 ≥ 0,90 (jeu d'origine).
- **Taux de réussite d'un bras** = nombre de graines SS / 10, avec intervalle de Wilson 95 %.
- **H-P1 soutenue** si taux(B-H) ≥ 0,8 ET taux(A) ≤ 0,3 ET l'intervalle de B-H ne chevauche pas celui de A ; **rejetée** si taux(B-H) ≤ taux(B) + 0,1.
- **H-P2 soutenue** si taux(B-HH) ≥ taux(B-H) + 0,2 ; sinon la portée globale n'ajoute rien.
- **H-P3 soutenue** si taux(O) ≥ 0,9 ; si taux(O) < 0,8, l'échec n'est pas un problème d'accès à l'information.
- **H-P4** : taux(A) ≤ 0,2 et taux(B) ≤ 0,4 (attente) ; tout écart est rapporté.
- **H-S** : voir § 1. Procédure : pour chaque bras, graine de meilleur score de validation structurelle (égalités : plus petit numéro de graine), sa performance de test est rapportée ; Spearman entre validation et test sur les 10 graines.
- **Critères CS1–CS7 d'origine** évalués sur chaque graine SS et sur la moyenne de chaque bras ; non-régression : e2e G-1 ≥ celui de A − 0,05 pour toute graine SS.
- Aucun seuil n'est modifié après observation ; un échec est rapporté avec sa cause probable ; chaque bras est entraîné une seule fois (10 graines).

## 5. Contrôles scientifiques
Le parcours de graphe Java n'est utilisé qu'au bras O, déclaré plafond de diagnostic. Les tests de séparation oracle/réseau (trace de référence absurde sans effet, exécuteur n'exécutant que l'opération choisie par le réseau) sont rejoués sur chaque bras. Les graines d'entraînement, de validation structurelle, de test et de corpus secondaire sont disjointes (test JUnit).

## 6. Étude secondaire (hors critère central)
Corpus `PHYSICAL_ONLY_STRUCT` : le corpus d'origine + n/2 épisodes avec distracteurs et chaînes concurrentes (GoalGenerator, graines ≥ 9 600 000, familles G-2..G-8, longueurs 1–3, surface d'entraînement), pour A et B, graines 1–3. Un succès ici ne démontre PAS le critère central (le modèle voit alors des distracteurs) ; il mesure ce que l'architecture apporte avec ces données.

## 7. Limites déclarées d'avance
Monde synthétique ; ontologie fournie à la main ; 10 graines (puissance limitée : un taux de 8/10 contre 2/10 est détectable, des écarts plus fins non) ; relations inédites limitées à des topologies ; régime principal (IID, COMPOSITIONAL, NESTED) non rejoué ; NESTED, réification et unités restent des axes distincts non modifiés.
