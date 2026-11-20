# Diagnostic expérimental : pourquoi le transfert physique → temporel échoue

Modèles : entraînés en régime PHYSICAL_ONLY (quantités physiques seulement ; ancrage sans supervision des concepts temporels), 24 epochs, n=500, graines 1–3, variantes A et C. Jeux de test et métriques d'origine inchangés. Cellules : moyenne % (min–max sur les graines). Évaluation étage par étage en forçage par la trace de référence (argument, structure, opération) ; calcul = exécuteur déterministe sous forçage ; bout-en-bout = déroulement libre.

## 1. Les étages séparés

| condition | argument A | argument B | structure (compétence) | opération | calcul | bout-en-bout libre |
|---|---|---|---|---|---|---|
| A_INITIAL — quantités physiques (référence) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) |
| A_INITIAL — contraintes temporelles inédites | 76 (60–85) | 44 (40–47) | 40 (40–41) | 70 (43–84) | 100 (100–100) | 0 (0–0) |
| C_EMERGENT — quantités physiques (référence) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) |
| C_EMERGENT — contraintes temporelles inédites | 71 (66–80) | 56 (40–69) | 53 (40–71) | 61 (52–79) | 100 (100–100) | 8 (2–19) |

## 1b. Nouveauté de STRUCTURE vs nouveauté de JETONS

L'entraînement physique ne contient que des chaînes de 1 modificateur et AUCUN fait modificateur distracteur ; le test temporel mélange chaînes de 1 et 2 et ajoute parfois un distracteur de type modificateur. On sépare : S1 = chaîne de 1 sans distracteur modificateur (structure DÉJÀ vue), puis les structures nouvelles. « jetons physiques » = les 5 facteurs remplacés (structure inchangée).

| condition | argument A | argument B | structure (compétence) | opération | calcul | bout-en-bout libre |
|---|---|---|---|---|---|---|
| A_INITIAL — S1 : chaîne 1, sans distracteur modificateur (n=35) — jetons temporels | 85 (69–96) | 57 (50–63) | 50 (50–50) | 79 (63–91) | 100 (100–100) | 0 (0–0) |
| A_INITIAL — S1 : chaîne 1, sans distracteur modificateur — jetons physiques | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) |
| A_INITIAL — S2 : chaîne 1, avec distracteur modificateur (n=15) — jetons temporels | 77 (50–90) | 54 (50–57) | 51 (50–53) | 71 (33–93) | 100 (100–100) | 0 (0–0) |
| A_INITIAL — S2 : chaîne 1, avec distracteur modificateur — jetons physiques | 100 (100–100) | 90 (80–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 80 (60–100) |
| A_INITIAL — S3 : chaîne 2, sans distracteur modificateur (n=30) — jetons temporels | 76 (63–84) | 37 (33–40) | 34 (33–34) | 66 (38–80) | 100 (100–100) | 0 (0–0) |
| A_INITIAL — S3 : chaîne 2, sans distracteur modificateur — jetons physiques | 86 (83–90) | 59 (54–69) | 67 (67–67) | 94 (85–100) | 100 (100–100) | 0 (0–0) |
| A_INITIAL — S4 : chaîne 2, avec distracteur modificateur (n=20) — jetons temporels | 67 (48–78) | 36 (33–38) | 33 (33–33) | 67 (35–83) | 100 (100–100) | 0 (0–0) |
| A_INITIAL — S4 : chaîne 2, avec distracteur modificateur — jetons physiques | 82 (80–83) | 55 (50–60) | 67 (67–67) | 100 (100–100) | 100 (100–100) | 0 (0–0) |
| C_EMERGENT — S1 : chaîne 1, sans distracteur modificateur (n=35) — jetons temporels | 82 (76–90) | 79 (50–99) | 63 (51–81) | 77 (71–80) | 100 (100–100) | 14 (0–37) |
| C_EMERGENT — S1 : chaîne 1, sans distracteur modificateur — jetons physiques | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) |
| C_EMERGENT — S2 : chaîne 1, avec distracteur modificateur (n=15) — jetons temporels | 76 (60–87) | 70 (50–83) | 68 (50–97) | 51 (20–80) | 100 (100–100) | 18 (0–40) |
| C_EMERGENT — S2 : chaîne 1, avec distracteur modificateur — jetons physiques | 100 (100–100) | 90 (77–100) | 100 (100–100) | 98 (93–100) | 100 (100–100) | 78 (53–93) |
| C_EMERGENT — S3 : chaîne 2, sans distracteur modificateur (n=30) — jetons temporels | 70 (63–78) | 43 (33–56) | 44 (33–59) | 59 (42–82) | 100 (100–100) | 0 (0–0) |
| C_EMERGENT — S3 : chaîne 2, sans distracteur modificateur — jetons physiques | 85 (82–88) | 52 (49–54) | 67 (67–67) | 98 (97–100) | 100 (100–100) | 0 (0–0) |
| C_EMERGENT — S4 : chaîne 2, avec distracteur modificateur (n=20) — jetons temporels | 58 (53–67) | 42 (33–48) | 46 (33–65) | 54 (38–75) | 100 (100–100) | 0 (0–0) |
| C_EMERGENT — S4 : chaîne 2, avec distracteur modificateur — jetons physiques | 82 (80–83) | 48 (38–55) | 67 (67–67) | 98 (95–100) | 100 (100–100) | 2 (0–5) |

## 2. Substitution de facteurs — A_INITIAL

**Temporel → vocabulaire physique** (un facteur de surface remplacé à la fois ; valeurs, structure et trace inchangées). « tout » = les 5 facteurs ; « tout sauf X » = suffisance/nécessité de X.

| condition | argument A | argument B | structure (compétence) | opération | calcul | bout-en-bout libre |
|---|---|---|---|---|---|---|
| temporel (inchangé) | 76 (60–85) | 44 (40–47) | 40 (40–41) | 70 (43–84) | 100 (100–100) | 0 (0–0) |
| seulement GOAL | 75 (61–84) | 55 (49–62) | 73 (65–80) | 88 (87–91) | 100 (100–100) | 10 (5–20) |
| seulement DOMAIN | 77 (61–86) | 44 (40–47) | 40 (40–41) | 70 (43–83) | 100 (100–100) | 0 (0–0) |
| seulement SUBJ | 75 (62–93) | 63 (55–71) | 51 (40–71) | 91 (79–98) | 100 (100–100) | 13 (0–40) |
| seulement PRED | 79 (64–88) | 52 (40–61) | 40 (40–40) | 73 (46–88) | 100 (100–100) | 0 (0–1) |
| seulement UNIT | 75 (60–84) | 47 (40–55) | 40 (40–41) | 87 (77–98) | 100 (100–100) | 0 (0–1) |
| TOUT (5 facteurs) | 90 (89–92) | 73 (69–78) | 80 (80–80) | 98 (94–100) | 100 (100–100) | 47 (44–50) |
| tout SAUF GOAL | 80 (70–92) | 72 (70–74) | 57 (40–75) | 99 (97–100) | 100 (100–100) | 21 (0–44) |
| tout SAUF DOMAIN | 90 (89–92) | 73 (68–78) | 80 (80–80) | 98 (94–100) | 100 (100–100) | 47 (44–50) |
| tout SAUF SUBJ | 77 (64–84) | 63 (55–69) | 79 (76–80) | 95 (89–99) | 100 (100–100) | 27 (11–37) |
| tout SAUF PRED | 90 (89–92) | 73 (70–78) | 80 (80–80) | 98 (96–100) | 100 (100–100) | 47 (44–50) |
| tout SAUF UNIT | 90 (89–92) | 75 (72–81) | 80 (80–80) | 98 (94–100) | 100 (100–100) | 49 (47–50) |

**Physique → vocabulaire temporel** (même intervention en sens inverse, sur des quantités physiques que le modèle sait traiter).

| condition | argument A | argument B | structure (compétence) | opération | calcul | bout-en-bout libre |
|---|---|---|---|---|---|---|
| physique (inchangé) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) |
| seulement GOAL | 88 (80–99) | 100 (99–100) | 69 (50–89) | 100 (100–100) | 100 (100–100) | 36 (0–76) |
| seulement DOMAIN | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) |
| seulement SUBJ | 87 (81–95) | 97 (95–99) | 99 (98–100) | 100 (99–100) | 100 (100–100) | 70 (57–88) |
| seulement PRED | 100 (100–100) | 100 (99–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (99–100) |
| seulement UNIT | 100 (100–100) | 100 (100–100) | 100 (99–100) | 100 (100–100) | 100 (100–100) | 99 (98–100) |
| TOUT (5 facteurs) | 88 (79–93) | 58 (50–72) | 51 (50–52) | 93 (86–99) | 100 (100–100) | 0 (0–0) |

## 2. Substitution de facteurs — C_EMERGENT

**Temporel → vocabulaire physique** (un facteur de surface remplacé à la fois ; valeurs, structure et trace inchangées). « tout » = les 5 facteurs ; « tout sauf X » = suffisance/nécessité de X.

| condition | argument A | argument B | structure (compétence) | opération | calcul | bout-en-bout libre |
|---|---|---|---|---|---|---|
| temporel (inchangé) | 71 (66–80) | 56 (40–69) | 53 (40–71) | 61 (52–79) | 100 (100–100) | 8 (2–19) |
| seulement GOAL | 78 (70–84) | 60 (54–66) | 76 (70–80) | 72 (65–81) | 100 (100–100) | 23 (19–26) |
| seulement DOMAIN | 72 (67–80) | 56 (40–69) | 55 (40–73) | 62 (53–80) | 100 (100–100) | 10 (2–22) |
| seulement SUBJ | 75 (66–90) | 68 (67–71) | 53 (41–68) | 93 (89–98) | 100 (100–100) | 9 (2–18) |
| seulement PRED | 72 (65–82) | 58 (40–70) | 55 (40–75) | 64 (53–83) | 100 (100–100) | 11 (1–27) |
| seulement UNIT | 73 (68–82) | 54 (40–68) | 54 (40–79) | 76 (63–93) | 100 (100–100) | 10 (0–29) |
| TOUT (5 facteurs) | 90 (89–92) | 69 (64–72) | 80 (80–80) | 98 (97–100) | 100 (100–100) | 47 (44–49) |
| tout SAUF GOAL | 83 (74–90) | 69 (64–72) | 72 (55–80) | 98 (96–100) | 100 (100–100) | 34 (20–43) |
| tout SAUF DOMAIN | 90 (89–92) | 69 (64–71) | 80 (80–80) | 98 (97–100) | 100 (100–100) | 47 (44–49) |
| tout SAUF SUBJ | 80 (72–86) | 67 (65–69) | 80 (80–80) | 81 (73–95) | 100 (100–100) | 34 (31–40) |
| tout SAUF PRED | 89 (88–92) | 69 (64–73) | 80 (80–80) | 97 (95–100) | 100 (100–100) | 46 (43–48) |
| tout SAUF UNIT | 90 (89–92) | 70 (67–72) | 80 (80–80) | 93 (88–99) | 100 (100–100) | 48 (44–50) |

**Physique → vocabulaire temporel** (même intervention en sens inverse, sur des quantités physiques que le modèle sait traiter).

| condition | argument A | argument B | structure (compétence) | opération | calcul | bout-en-bout libre |
|---|---|---|---|---|---|---|
| physique (inchangé) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) |
| seulement GOAL | 89 (70–100) | 99 (98–100) | 83 (55–99) | 99 (98–100) | 100 (100–100) | 62 (5–91) |
| seulement DOMAIN | 100 (100–100) | 100 (100–100) | 100 (99–100) | 100 (100–100) | 100 (100–100) | 100 (99–100) |
| seulement SUBJ | 90 (85–99) | 99 (97–100) | 99 (97–100) | 99 (99–100) | 100 (100–100) | 78 (69–95) |
| seulement PRED | 100 (100–100) | 99 (98–100) | 100 (99–100) | 100 (100–100) | 100 (100–100) | 98 (96–100) |
| seulement UNIT | 99 (99–100) | 100 (100–100) | 100 (99–100) | 100 (100–100) | 100 (100–100) | 98 (95–100) |
| TOUT (5 facteurs) | 91 (84–97) | 75 (50–97) | 62 (53–72) | 89 (88–90) | 100 (100–100) | 18 (0–33) |

## 3. Sur quoi s'appuie le modèle ? (quantités physiques, domaine d'entraînement)

Occlusion : un emplacement (jeton neutre `<EMPTY>`) des faits modificateur ou de base. Si l'accuracy chute quand on masque le SUJET ou l'UNITÉ, le mécanisme dépend d'éléments propres au domaine.

| condition | argument A | argument B | structure (compétence) | opération | calcul | bout-en-bout libre |
|---|---|---|---|---|---|---|
| A_INITIAL — aucune occlusion | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) |
| masque sujet des faits MODIFICATEUR | 100 (100–100) | 100 (100–100) | 100 (99–100) | 100 (99–100) | 100 (100–100) | 99 (98–100) |
| masque prédicat (mot de relation / HAS_VALUE) des faits MODIFICATEUR | 100 (100–100) | 100 (100–100) | 100 (100–100) | 63 (61–65) | 100 (100–100) | 63 (61–65) |
| masque valeur des faits MODIFICATEUR | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) |
| masque unité des faits MODIFICATEUR | 100 (100–100) | 100 (100–100) | 100 (100–100) | 94 (83–100) | 100 (100–100) | 94 (83–100) |
| masque sujet des faits BASE | 83 (79–89) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 68 (59–80) |
| masque prédicat (mot de relation / HAS_VALUE) des faits BASE | 100 (100–100) | 100 (99–100) | 100 (100–100) | 99 (98–100) | 100 (100–100) | 99 (96–100) |
| masque valeur des faits BASE | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) |
| masque unité des faits BASE | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) |

Blocs d'entrée du SÉLECTEUR D'OPÉRATION mis à zéro (colonne « opération » seule significative) :

| condition | argument A | argument B | structure (compétence) | opération | calcul | bout-en-bout libre |
|---|---|---|---|---|---|---|
| bloc opA = 0 | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) |
| bloc opB = 0 | 100 (100–100) | 100 (100–100) | 100 (100–100) | 83 (54–99) | 100 (100–100) | 83 (54–99) |
| bloc opCtx = 0 | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) |
| bloc opSkill = 0 | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) | 100 (100–100) |
| bloc opPool = 0 | 100 (100–100) | 100 (100–100) | 100 (100–100) | 99 (96–100) | 100 (100–100) | 99 (96–100) |

## 4. Représentations apprises (embeddings composés des faits)

| sonde / indicateur | valeur (moyenne, min–max sur graines) | lecture |
|---|---|---|
| (a) le DOMAINE (physique vs temporel) est décodable linéairement depuis l'embedding d'un fait | 100 (100–100) % | proche de 100 % : le domaine domine la représentation |
| (b) rôle « modificateur / base » : sonde apprise sur le physique, testée sur le temporel | 58 (36–75) % | la structure relationnelle se transfère-t-elle ? |
| (c1) opération ADD/SUB décodable, DANS le domaine physique (hors échantillon) | 100 (100–100) % | |
| (c2) la même sonde appliquée aux faits TEMPORELS | 95 (88–100) % | 50 % = aucun transfert |
| (d1) variance des embeddings de modificateurs expliquée par le DOMAINE (eta²) | 0.22 (0.18–0.30) | |
| (d2) … expliquée par l'OPÉRATION (eta²) | 0.15 (0.14–0.16) | |
| (e1) cos(axe « REL_MINUS − REL_PLUS » physique, même axe temporel) | 0.89 (0.87–0.92) | 1 = axe d'opération partagé entre domaines |
| (e2) cos(REL_MINUS temporel, REL_MINUS physique) | 0.63 (0.58–0.65) | |
| (e3) cos(REL_MINUS temporel, REL_PLUS physique) | 0.17 (0.12–0.27) | si e2 ≈ e3, l'embedding temporel n'est pas aligné sur le sens de l'opération |
| (e4) décalage de domaine / amplitude de l'axe d'opération | 0.83 (0.76–0.92) | >1 : le domaine déplace l'embedding plus que l'opération |

## 5. Signal d'entraînement et gradients (graine 1, variante A_INITIAL)

Par groupe de jetons : norme moyenne du gradient de la table d'embeddings de concepts (par ligne), sur 150 sessions de RAISONNEMENT physique, puis sur 60 épisodes d'ANCRAGE temporel ; déplacement des lignes depuis l'initialisation.

| groupe de jetons | gradient (perte de raisonnement) | gradient (ancrage seul) | déplacement depuis l'init |
|---|---|---|---|
| mots d'opération/relation (partagés) | 0.302 | 0.728 | 0.527 |
| unités PHYSIQUES (OBJETS, KG, EUROS) | 1.17 | 0.00 | 0.312 |
| unités TEMPORELLES (HEURES, HEURE_ABS, MINUTES) | 0.00 | 3.22 | 0.275 |
| sujets PHYSIQUES (+ AJUSTEMENT, EXPR) | 1.89 | 0.00 | 0.389 |
| sujets TEMPORELS (événements, rôles) | 0.00 | 2.49 | 0.675 |
| objectifs vus (COMPUTE, COMPARE, LOCATE, IDENTIFY) | 1.13 | 0.00 | 0.542 |
| objectif temporel GOAL_ARRIVAL_TIME | 0.00 | 2.60 | 0.463 |
| domaines physiques | 0.404 | 0.00 | 0.274 |
| domaine temporel ORGANISER_VOYAGE | 0.00 | 0.00 | 0.00 |
| prédicat AT_TIME (temporel) | 0.00 | 7.47 | 0.441 |
| prédicat HAS_VALUE (physique) | 4.03 | 0.00 | 0.269 |

Part du gradient total (|g|) par module pendant l'entraînement au raisonnement physique :

| module | part |
|---|---|
| comp | 64.2 % |
| ctx | 2.8 % |
| enc | 6.3 % |
| modulator | 0.0 % |
| opsel | 1.6 % |
| pool | 5.4 % |
| ptrA | 13.9 % |
| ptrB | 0.1 % |
| reify | 0.0 % |
| root | 5.5 % |
| skill | 0.0 % |
| skillnet | 0.3 % |
| summary | 0.0 % |

## 6. Données d'entraînement

Jetons distincts des épisodes de test temporels, par emplacement : vus dans le RAISONNEMENT d'entraînement / vus seulement dans l'ANCRAGE / jamais vus.

| emplacement | jetons distincts | vus (raisonnement) | ancrage seul | jamais vus |
|---|---|---|---|---|
| domaine | 1 | 0 | 0 | 1 |
| objectif | 1 | 0 | 0 | 1 |
| prédicat | 4 | 2 | 2 | 0 |
| sujet | 10 | 0 | 10 | 0 |
| unité | 2 | 0 | 2 | 0 |
| valeur | 24 | 23 | 1 | 0 |

Entraînement physique : 1500 épisodes, 5020 faits ; profondeurs de chaîne : {0=500, 1=1000}.
**Raccourci confondu** : 100.0 % des faits « modificateur » (ceux qui portent un mot d'opération) ont pour sujet AJUSTEMENT ou EXPR ; et ces sujets ne désignent QUE des modificateurs. Le sujet est donc un indice parfaitement corrélé au rôle, au même titre que le prédicat.

## 7. Généralisation compositionnelle (modèles du régime principal, graine 1)

Modèles du régime principal (graine 1). Précision par étage ; « nb de pas juste » = le déroulement libre fait exactement le bon nombre de pas.

| modèle / sous-ensemble | n | argument A | argument B | structure (compétence) | opération | calcul | libre | nb de pas juste |
|---|---|---|---|---|---|---|---|---|
| A_INITIAL — physique, chaîne de 2 (jamais vue : entraînement = chaînes de 1) | 50 | 95 | 73 | 81 | 97 | 100 | 12 | 40 |
| A_INITIAL — physique, chaîne de 3 | 50 | 91 | 63 | 76 | 96 | 100 | 2 | 8 |
| A_INITIAL — temporel, chaîne de 3 (entraînement = 1 ou 2) | 60 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |

Précision PAR INDICE DE PAS (forçage ; A_INITIAL, tout le jeu compositionnel) : pas 1 (n=160) A 100 / B 69 / compétence 100 / op 96 ; pas 2 (n=160) A 100 / B 70 / compétence 83 / op 100 ; pas 3 (n=160) A 89 / B 90 / compétence 69 / op 99 ; pas 4 (n=110) A 92 / B 100 / compétence 100 / op 100 ; 

| C_EMERGENT — physique, chaîne de 2 (jamais vue : entraînement = chaînes de 1) | 50 | 95 | 75 | 83 | 78 | 100 | 4 | 36 |
| C_EMERGENT — physique, chaîne de 3 | 50 | 89 | 63 | 78 | 81 | 100 | 0 | 10 |
| C_EMERGENT — temporel, chaîne de 3 (entraînement = 1 ou 2) | 60 | 99 | 100 | 100 | 100 | 100 | 97 | 100 |

Précision PAR INDICE DE PAS (forçage ; C_EMERGENT, tout le jeu compositionnel) : pas 1 (n=160) A 100 / B 71 / compétence 100 / op 78 ; pas 2 (n=160) A 100 / B 73 / compétence 84 / op 94 ; pas 3 (n=160) A 89 / B 86 / compétence 72 / op 97 ; pas 4 (n=110) A 86 / B 100 / compétence 100 / op 100 ; 

