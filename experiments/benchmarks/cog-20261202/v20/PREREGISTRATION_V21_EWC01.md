# V21 — Préenregistrement EWC-01 : pilote comportemental borné de consolidation (stabilité–plasticité)

Figé (`freeze-ewc01.txt`) avant exécution. Code : `RelEwc.java` + composant générique `fr.rcrn.neural.ad.Consolidation` (25 contrôles, `selftest-consolidation.txt`) ; autotest `selftest-relewc.txt`. Ne modifie aucun résultat antérieur ; ne combine pas EWC avec MEM-01, LAT-01 ou d'autres extensions architecturales ; C1–C4, cogd, split de test, jeux ARC réservés intacts ; les « partitions diagnostiques » de ce protocole sont les tâches de chaîne ci-dessous (aucune cellule de C1–C4, aucune évaluation COMP).

## 1. Tâches (capacités élémentaires effectivement maîtrisées ; contexte identifiable par jetons)
Chaîne **P1** : A = LT_ID (3 relations LT, opération ID) → B = SUC_ID (3 relations SUC, ID) → C = NONID_D1 (cellules d'entraînement de D1 avec NEG/SWP, relations LT et SUC). Chaîne **P2** : A = IDENT (lire la valeur d'une propriété ; sortie = jeton de valeur) → B = REL_ID (6 relations, ID) → C = NONID_D1. Les tâches sont distinguées par leurs jetons (marqueur de tâche, jeton de relation, jeton d'opération) : contexte identifiable, sortie OK/FAIL ou valeur. Exemples frais (aucune répétition).
Modèle : Transformer plat 3 couches d=64 (118 917 paramètres), lot 32, lr 1e-3 constant après échauffement de 100 pas par étape, clipping 1,0, graine 1 ; Adam (le gradient EWC est ajouté au gradient moyenné du lot avant le clipping ; l'interaction avec la normalisation d'Adam est une limite consignée).
**Maîtrise** : une étape s'arrête dès que l'exactitude ≥ 0,97 sur 400 exemples d'arrêt (contrôle tous les 5 120 exemples) ou au plafond (A 60 000, B 80 000, C 120 000 exemples) ; la tâche est **maîtrisée** si l'exactitude ≥ 0,97 sur un jeu de test séparé de 800 exemples. Une capacité non maîtrisée n'est pas mesurée en conservation (« NON_MAITRISEE »).

## 2. Étape 1 : reproduire l'oubli (E0 seul)
E0 (séquentiel sans consolidation) sur P1 et P2. **Oubli mesurable** pour une chaîne si toutes les étapes sont maîtrisées et si l'exactitude de A (ou de B après C) baisse d'au moins 0,10 en valeur absolue après l'étape suivante. Si aucune chaîne ne présente d'oubli mesurable : le pilote s'arrête, résultat consigné (pas de comparaison EWC). Sinon les étapes 2–3 portent sur les chaînes à oubli mesurable. Diagnostics sur E0 (hors critère) : chevauchement des Fisher A/B (Kirkpatrick et al. annexe 4.3 : traces unitaires, Fréchet 1 − d²) ; **pertinence fonctionnelle de la Fisher** : bruit gaussien d'écart-type 0,1 × RMS des poids appliqué à 1 % / 5 % des paramètres de plus forte Fisher, de plus faible Fisher, ou tirés au hasard, chute d'exactitude de A.

## 3. Étape 2 : conditions et λ (1 graine)
Fisher : SAMPLED (cibles tirées de la distribution prédictive du modèle), unité SEQUENCE (une ligne supervisée par exemple : équivalent à TOKEN), 1 000 exemples frais de la tâche, **normalisée par sa moyenne** (Fisher moyenne = 1 : λ est comparable entre E1–E4) ; pénalité ½ λ F (θ − θ*)² ; EWC classique = un enregistrement (ancre, Fisher) par tâche, pénalités sommées ; Online EWC = F* = γ F* + F, ancre = paramètres actuels, une seule pénalité (γ = 0,9 ; γ = 1 = Fisher sommée de Huszár ajouté à l'étape 3 si utile).
| Code | Condition | λ |
|---|---|---|
| E0 | séquentiel sans consolidation | — |
| E1 | L2 uniforme (Fisher = 1, mêmes enregistrements/normalisation que E2) | {1, 10, 100} |
| E2 | EWC classique | {1, 10, 100} |
| E3 | Online EWC (γ = 0,9) | {1, 10, 100} |
| E4 | Fisher permutée (même distribution de valeurs, association aux poids détruite) | λ retenu pour E2 |
| E5 | rejeu sans EWC (1 000 exemples stockés par tâche passée ; moitié du lot) | — |
| E6 | rejeu + EWC classique | lancée seulement si max(gain de conservation de E2 au λ retenu, de E5) ≥ 0,10 et aucun n'atteint la conservation du plafond J à 0,03 près |
| J | apprentissage conjoint (plafond, accès aux anciennes données) : modèle neuf sur le mélange des tâches vues (J1 : A+B ; J2 : A+B+C) | — |
**λ retenu** (par condition) : valeur maximisant la moyenne des exactitudes finales (A, B, C après l'étape C) parmi les λ pour lesquels chaque nouvelle tâche est maîtrisée (acquisition ≤ 2 × celle de E0) ; sinon « aucun compromis exploitable ».
## 4. Mesures (matrice tâches × étapes)
Exactitude de chaque tâche après chaque étape ; exemples nécessaires à chaque acquisition (plasticité) ; déplacement des paramètres (norme L2 de θ_après − θ_avant) ; valeur de la pénalité ; temps réel et mémoire de consolidation (doubles : classique linéaire en nombre de tâches, online constant) ; perte de conservation moyenne ; transfert rétroactif (A après B,C − A après A) et vers l'avant (exemples d'acquisition de B,C par rapport à E0).
## 5. Critères (pilote, 1 graine)
**Compromis exploitable** : il existe un λ tel que (i) chaque nouvelle tâche est maîtrisée avec ≤ 2 × les exemples de E0 et (ii) la moyenne des exactitudes des anciennes tâches après l'étape C ≥ celle de E0 + 0,10. Un système qui conserve en cessant d'apprendre n'est pas un succès. **Apport de la Fisher** : E2 (λ retenu) conserve ≥ E1 (λ retenu) + 0,05 **et** ≥ E4 + 0,05 ; sinon rapporté comme « pas d'apport de l'information de Fisher au-delà de la limitation du déplacement / de la distribution d'importance ». **Online vs classique** : comparaison descriptive des conservations et de la mémoire. Un résultat 1 graine n'établit rien : si un compromis exploitable est observé, l'étape 3 (réplication à 3 graines de E0, E1, E2, E3, E4 au λ retenu) est déclenchée ; sinon aucune extension.
## 6. Hors périmètre / limites
Pas d'EWC par groupes de paramètres (encodeur, regroupement, interfaces, mémoire associative/procédurale, raisonnement continu : préparés dans `ARCHITECTURE_V21_MEMOIRES.md` via `groupMultiplier`, sans coefficients distincts fixés) ; pas de consolidation conditionnée par la fiabilité ; pas d'expérience de révision de connaissance ; pas d'architecture conceptuelle ici (plat de référence). La Fisher diagonale est une approximation locale ; la stabilité des poids n'est pas la stabilité fonctionnelle des concepts.
