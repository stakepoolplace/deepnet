# Généralisation récursive, sélection relationnelle, réification et réutilisation — rapport scientifique

Critères : `RECURSIVE_GENERALIZATION_PREREGISTRATION.md` (écrit avant tout entraînement de ce protocole). Tableaux complets : `RECURSIVE_GENERALIZATION_RESULTS.md`. Traces réelles : `recursive_traces.md`. Tests : `RecursiveProtocolTest` (9 tests déterministes) ; les capacités APPRISES sont mesurées par `RecursiveBenchmark`, pas par JUnit. 3 graines, 24 epochs, n = 500, 100 épisodes INÉDITS par cellule (graines réservées, aucun recouvrement avec les corpus d'entraînement). Aucun seuil n'a été modifié ; les résultats historiques sont conservés.

## 0. Corrections d'implémentation survenues pendant l'étude (à lire avant les chiffres)
Deux défauts, tous deux corrigés, documentés (amendements 3 à 5) et couverts par des tests de régression : (i) l'ordre des abstractions de l'ontologie était non déterministe sous exécution parallèle ; (ii) les nœuds résultat étaient repérés par un préfixe d'identifiant au lieu de la provenance, si bien que V3/V4 n'avaient jamais été exécutées comme prévu. Tous les résultats ci-dessous proviennent de modèles ré-entraînés avec le code corrigé. Les chiffres antérieurs sont archivés (`transfer_v2_original/`, `transfer_pre_resultfix/`), non comparables.

## 1. Fin des expériences en cours (R1–R8, amendement 6, CEST-15)
| critère | résultat |
|---|---|
| R1 (S3 et S4 ≥ 0,50) | Z0RW : S3 = 100 %, **S4 = 13 % : NON satisfait**. Z0RW-D (amendement 6) : S3 = 0,83, S4 = 0,88, S2 = 0,83 : **satisfait en moyenne** |
| R2, R4 (Z0RW) | satisfaits (TEMPORAL_RELWORDS 0,70, NATIVE 0,75 ; opération 1,00 / 0,00 permutée) |
| R3 | non satisfait (étage « structure » 0,90 sur NATIVE) |
| R5 non-régression | physique seul : satisfait pour Z0RW ; **régime principal NON satisfait** (IID 0,80 Z0RW, 0,86 Z2RW) |
| R6 / métrique COMPOSITIONAL (seuil de CEST-15 = 0,50) | **satisfait** : Z0RW 0,85 (71–100), Z2RW 0,54 (40–78) |
| R8 | satisfait (porte 1,00) mais le monde synthétique l'encode directement |
| CEST-15 JUnit | **reste rouge** (ancien modèle C, 0,375) ; non modifié |
- **Amendement 6 (Z0RW-D)** : les modificateurs distracteurs d'entraînement corrigent S2/S4 (attribution +0,75) mais introduisent une **instabilité de graine** : graines 1–2 parfaites (100 % partout), graine 3 effondrée sur la seule SÉLECTION DE L'OPÉRATION (0,46 ; arguments et structure à 100 %). Critère de non-dégradation (S3 ≥ S3(Z0RW) − 0,05) NON satisfait ; R5 (S1 minimum ≥ 0,90) NON satisfait.
- **Cause probable de l'échec R5 en régime principal** : NESTED (conversion d'unité puis soustractions) à 0 % pour Z0RW sur les 3 graines, autres familles à 100 %. La trace montre une compétence ARITHMETIC prédite à la place de CONVERSION (l'opération CONV est pourtant bien prédite) : l'ontologie place MINUTES et HEURES sous la même abstraction et l'anonymisation masque l'identité des feuilles une fois sur deux. Non corrigé (invaliderait tous les modèles) ; hypothèse non vérifiée par ablation.

## 2. Protocole A — généralisation de longueur (entraînement : UNE transformation)
Bout-en-bout libre, 3 graines (min–max) :
| variante | 1 | 2 | 3 | 4 | 5 étapes (TEMP_NATIVE) |
|---|---|---|---|---|---|
| **Z0RW** | 100 | 100 | 96 (88–100) | 93 (78–100) | 92 (77–100) |
| Z0RW-D | 85 | 73 | 70 | 68 | 68 (graine 3 effondrée) |
| Z0, Z0R, Z0RW-N, Z0RW-SV | 100 | 0 | 38 | 7 | 9 |
| A_INITIAL, A+FI | 0–12 | 10–15 | 3–4 | 5–6 | 4–6 |
En PHYS et TEMP_REL, **Z0RW = 100 % aux 5 longueurs**. Détail Z0RW (TEMP_NATIVE) : exactitude d'étape 99–100 %, arguments A et B 100 %, opération 98–100 %, **décision CONTINUER/TERMINER 100 % à chaque indice d'étape 1–5**, nombre d'étapes exact 100 %, arrêt prématuré 0 %, continuation inutile 0 %, dépendances du graphe valides 100 %, erreurs de pointeur 0 %.
- **L1 satisfait** (3 domaines), **L2 satisfait** (décision 100 % à tous les indices ; pas de profil spécialisé à 2 pas), « récursion apprise » non rejetée (0,96 à la longueur 3).
- **L3 (contrôles ≤ 0,30 à la longueur 3) : NON satisfait tel que formulé** — Z0RW-N et Z0 font 0,38 (A_INITIAL 0,04 satisfait). Ce 0,38 est une réussite fortuite (la chaîne s'arrête après 1 étape et la réponse coïncide dans une minorité de cas). La règle d'attribution (rejet si B égale A à 0,10 près) n'est pas déclenchée : 0,38 contre 0,96.
- Attribution : la RÉÉCRITURE du graphe (ensemble actif + résultat réifié comme fait ordinaire) produit la généralisation de longueur (+1,00 contre Z0 et Z0R). Le zoom seul ne la produit pas (Z0 : 0 % à 2 étapes) mais permet le transfert entre domaines sur chaînes de 1 (Z0 100 % vs A_INITIAL 0 % en TEMP).

## 3. Protocole B — la sélection dépend-elle des relations ?
- **Arguments : oui.** Erreurs de pointeur ≈ 0 % dans toutes les familles pour Z0RW et Z0RW-D.
- **Contrefactuels (Z0RW)** : CF-1 permuter les identités sans changer les relations → trace identique 100 % ; **CF-2 permuter les relations sans changer les concepts → B conforme à la nouvelle structure 100 %, accord avec l'ancienne sélection 0 %** ; CF-3 concepts sans relation pertinente → conclusion stable 98–100 %. Contrastes : Z0RW-N 58 % / 56 % (ne suit pas les relations), A_INITIAL CF-1 9–27 % (dépend des identités). **CF-4 (relation essentielle supprimée → arrêt à la rupture) NON satisfait** : Z0RW 0–1 %, Z0RW-D 67 %.
- **Hypothèse du raccourci SOUTENUE** : sans corpus à distracteurs, Z0RW fait 0 % (PHYS) / 2 % (TEMP) sur S-2 ; Z0RW-D 100 % (PHYS).
- **S-1 satisfait (100 %) ; S-7 (relations transversales) satisfait (100 %) ; S-2/S-3 satisfaits pour Z0RW-D en PHYS (100 %)**.
- **S-4 (deux chaînes concurrentes), S-5 (branche incorrecte plus courte), S-6 (plus longue), S-8 (cycles non pertinents) : ÉCHEC, 0 à 9 %, même pour Z0RW-D.** Les critères S2 et S4 NE sont PAS satisfaits.
- **Cause (mesurée)** : dans ces familles, arrêt prématuré = 0 %, **continuation inutile = 100 %**, erreurs de pointeur = 0 %. Le modèle choisit correctement les arguments de la chaîne de l'objectif, puis CONTINUE dans la chaîne concurrente (jusqu'à 6,98 étapes exécutées pour 2,5 attendues en S-6 ; la trace 5 se termine par une erreur d'unités). La décision TERMINER s'appuie sur le nombre de modificateurs en attente **sans tenir compte de leur pertinence pour l'objectif** : le résumé structurel du graphe compte globalement. C'est exactement la crainte formulée (« la présence de concepts non consommés ne doit pas suffire ») ; elle persiste pour les chaînes concurrentes et les cycles, que le corpus à distracteurs simples ne couvre pas.

## 4. Protocole C — réification et réutilisation
**Expérience A (propriétés de la pensée réifiée, 100 % des nœuds résultat)** : embedding fini et variable ; provenance (`SKILL_RESULT` + sources) 100 % ; dépendances DERIVED_FROM 100 % ; relations héritées 100 % ; **récupérable par l'attention (masse sur le résultat ≥ 0,9) 100 %** ; **utilisé comme argument A à l'étape suivante 100 %**. **Échec** : les emplacements valeur et unité ne sont PAS décodables depuis l'embedding du résultat (NUM 3 %, UNITÉ 19 % pour Z0RW ; seuil 95 %) : l'embedding composé conserve peu d'information décodable (le compositeur n'est entraîné à reconstruire que des faits).
**Expériences B/C (interventions causales, forçage, restauration exacte 100 %)** :
| variante | vecteur annulé / incompatible : décisions changées | structure retirée / d'un autre fait : décisions changées | e2e sous intervention | e2e sans intervention |
|---|---|---|---|---|
| **Z0RW** (structure seule) | **0 % / 0 %** | **90 % / 100 %** | structure : 12 % / 1 % | 97 % |
| Z0RW-N (ni l'un ni l'autre) | — | — | — | 12 % |
| Z0RW-SV (les deux) | **100 % / 100 %** | 0 % / 0 % | vecteur incompatible : 37 % | 12 % |
| Z0RW-V (vecteur seul) | 100 % / 100 % | 0 % / 0 % | 6 % | 14 % |
- **R-H1 satisfait** : dans la variante à structure seule, les décisions dépendent entièrement de la structure relationnelle de la pensée réifiée (changées dans 90–100 % des épisodes, bout-en-bout 97 % → 1–12 %) et pas du tout du vecteur (outil cohérent : 0 %).
- **Le vecteur réifié EST utilisé quand il est disponible** (changement 100 % pour SV et V) : l'énoncé « le vecteur n'est pas utilisé » est rejeté. **Mais l'utiliser détruit la généralisation de longueur** : Z0RW-SV (qui dispose pourtant de la structure) et Z0RW-V s'effondrent comme les variantes sans réécriture (0 % à 2 étapes) ; SV ignore la structure disponible (0 % de changement) et lit le vecteur. **R-H2 NON satisfait** : le vecteur seul est INSUFFISANT (bout-en-bout à 2 étapes 0,02).
- **Cause probable (NON vérifiée par ablation)** : le vecteur réifié rend le résultat reconnaissable comme tel (distribution spécifique à la profondeur 1) et rétablit le raccourci « un résultat existe → terminer » que la réécriture avait supprimé.
- **Ce qui est établi** : (i) la pensée réifiée comme NŒUD structuré (provenance, dépendances, relations héritées) est exploitée causalement et suffit à la récursion ; (ii) son embedding composé n'est pas nécessaire et, injecté tel quel, est nuisible à la généralisation. **Non testé** : une tâche où le CONTENU du résultat (et non sa structure) détermine la décision suivante ; sans elle, on ne peut pas conclure que le vecteur réifié serait utile.
- **Limite des variantes de la mission** : Z0RW est à la fois « A » et le cas où la représentation vectorielle n'est pas réinjectée ; l'ablation minimale a donc séparé les canaux structure / vecteur (B = ni l'un ni l'autre, C = les deux, V = vecteur seul).

## 5. Protocole D — réutilisation entre épisodes (Z2RW, poids strictement identiques : variation 0)
| condition | surface connue | surface différente |
|---|---|---|
| M0 mémoire intacte | 89 (80–100) | 82 (67–100) |
| M1 désactivée | 51 | 52 |
| M2 concept NON pertinent | 51 | 49 |
| **M3 relations modifiées** | **78 (53–100)** | **78 (55–100)** |
| M4 contenu d'une convention OPPOSÉE | 11 | 19 |
M0 ≥ 0,85 satisfait (0,86), M1 et M2 ≤ 0,60 satisfaits (0,51 / 0,50), **M4 ≤ 0,30 satisfait (0,15) : la décision suit le CONTENU de la focale rappelée** (la mémoire d'une convention opposée la renverse). **M3 NON satisfait (0,78)** : retirer les relations de la focale ne supprime presque pas l'effet : elle reste accessible par attention sur son contenu ; le rappel n'est pas conditionné à ses relations avec le graphe. Critère de rejet (M2 ou M3 ≥ 0,80) non déclenché (0,78). Z2RW inclut aussi l'émergence de focales : l'effet de la mémoire est confondu avec elle. Instabilité : IID principal 0,86, NO_COMPUTE à 0,5 pour deux graines.

## 6. Hypothèses
**Soutenues** : récursion apprise (profondeur 5 depuis la profondeur 1, décision TERMINER stable) ; sélection des arguments suivant les relations (CF-1, CF-2, CF-3 ; erreurs de pointeur 0 %) ; réification structurée utilisée causalement (R-H1) ; raccourci « modificateur restant → continuer » (S-2 : 0 % puis 100 % avec corpus distracteur) ; réutilisation d'une focale dont le contenu commande la décision (M4) sans modifier les poids ; zoom = condition du transfert entre domaines.
**Non soutenues** : sélection de l'ARRÊT par les relations pertinentes pour l'objectif (S-4/5/6/8 ; CF-4) ; l'embedding réifié conserve valeur et unité (3–19 %) ; le vecteur réifié suffit seul ou aide (V, SV s'effondrent) ; le rappel dépend des relations de la focale (M3) ; critères L3 stricts (contrôles à 0,38) ; non-régression en régime principal (NESTED).
**Attribuables** : à la réification STRUCTURÉE (réécriture du graphe) : toute la généralisation de longueur ; au zoom : le transfert physique → temporel sur chaînes courtes et la lecture de l'ontologie ; à la mémoire : l'effet de contenu M0 → M4 (confondu avec l'émergence).

## 7. Limites
Monde synthétique et ontologie fournie à la main ; 3 graines (une graine instable en Z0RW-D et Z2RW) ; aucune tâche de NÉCESSITÉ du contenu vectoriel ; opérations ADD/SUB uniquement dans les chaînes de test ; valeurs numériques absentes des décisions du moteur de zoom par construction (la valeur n'entre pas dans le graphe de focalisation) ; la décision d'arrêt lit un résumé structurel global défini dans le cycle RCRN (non dans le moteur de zoom).

## 8. Expériences qui seraient nécessaires (nouveau pré-enregistrement)
1. **Arrêt relatif à l'objectif** : calculer l'état de progression à partir des seuls modificateurs atteignables depuis l'accumulateur (ABOUT + séquence), pas de tout le graphe ; ré-entraîner et rejouer S-4/5/6/8 et CF-4 (cause directement mesurée ci-dessus).
2. **Ontologie plus fine** (MINUTES distinct de HEURES) pour NESTED ; ré-entraîner toutes les variantes.
3. **Ablation du vecteur réifié** (le rendre indistinguable des faits, ou le décorréler de la profondeur) pour tester l'hypothèse du raccourci « résultat reconnaissable » ; et une tâche à contenu NÉCESSAIRE (résultat booléen commandant l'opération suivante).
4. **Stabilité des graines** (Z0RW-D, Z2RW) : ≥ 10 graines, étude de la variance de la sélection d'opération.
5. **Mémoire** : séparer émergence et mémoire ; tester M3 avec suppression du nœud mémoire des clés de l'attention.
