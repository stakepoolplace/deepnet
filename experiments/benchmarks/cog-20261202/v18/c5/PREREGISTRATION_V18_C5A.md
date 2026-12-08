# Préenregistrement V18 — C5a : conservation des hypothèses et désaccord (états construits)

Gelé avant toute exécution sur les graines 201–224. Les pilotes (graines 1–4, 101–102, 301–308) sont diagnostiques ; ils ont servi à (i) corriger l'instrument du monde (acteur persistant, réponse locale = ouverture), (ii) constater que la famille vraie est **générée** (8/8) mais **hors des capacités de conservation étroites** (Δ=6 bits, K=8 : conservée 3/8), (iii) constater qu'une conservation large rend le désaccord non pondéré parasite (top-1 discriminant 4 %), un désaccord pondéré par la plausibilité (MDL) le corrigeant en partie (56 %). Ces trois constats ont fixé les arms ci-dessous ; ils ne sont pas des résultats confirmatoires.

## Question
Le moteur peut-il (a) générer la bonne explication, (b) la conserver parmi des rivales de même extension, (c) désigner une intervention réalisable qui les départage, sans que le désaccord soit dominé par des divergences non pertinentes ?

## Instrument (`world5.py`, `hyp5.py`, `c5a.py`)
Monde minimal : p = 4 acteurs (couleur, forme, orientation), 4 portes appariées + 1 chimère, 3 objets neutres, main persistante jusqu'à l'ouverture. Règle vraie T ∈ {col, shpr, ori} (graine mod 3). État construit : 150 événements aléatoires **sans aucun événement dissociant** (ambiguïté réelle), puis pour chacun des 4 états « main = acteur j » l'ensemble des clics possibles. `world.dissoc` (instrument) dit si un clic dissocie T de ses rivales (col, shpr, ori, shpn) ; **jamais fourni au moteur**. Mondes jumeaux sans chimère (aucune expérience dissociante).
Arms de rétention : **R0** = rétention actuelle (une hypothèse par extension, K=8, sans seuil Δ, égalités tirées) ; **R1** = classes d'extension (Δ=6 bits, K=8) × modèles de signature distincte sur sondes (≤4) ; **R1w** = idem avec Δ=16, K=16 (arm principal). **R2** = R1w + réévaluation des hypothèses de l'induction précédente (persistance).
Désaccord : **Du** (part minoritaire des modèles, un vote par modèle), **Dw** (masse minoritaire pondérée : poids de classe 2^-Δbits, partagé entre les modèles de la classe — pseudo-poids, pas une probabilité épistémique), **He** (entropie binaire des pseudo-poids ; exploratoire). Arm principal : R1w/Dw ; référence actuelle : R0/Du.
Sondes : états déjà observés × clic non effectué ; aucune transition future (test de fuite P5).

## Mesures (unité = monde, 24 mondes, 8 par T, graines 201–224, IC95 % bootstrap 10 000 graine 1805)
Génération (famille vraie dans l'ensemble des hypothèses compressives), conservation, nombre de classes/variantes, situations A (absente) / B (présente, aucune expérience disponible) / C (présente et discriminante), top-1 discriminant dans les états où une expérience discriminante existe (échec de rétention/sélection compté 0), AUC, part active, désaccord parasite, fausses annonces (monde sans chimère), fuite, persistance.

## Seuils
- P1 génération : moyenne ≥ 0,90.
- P2 conservation : R1w ≥ 0,80 et R1w − R0 ≥ +0,15 avec IC95 % > 0.
- P3 sélection : R1w/Dw top-1 ≥ 0,60 et AUC ≥ 0,70, et R1w/Dw − R0/Du top-1 ≥ +0,25 avec IC > 0.
- P4 (rapporté, non bloquant pour C5b) : fausses annonces R1w/Dw ≤ 0,25 ; en cas d'échec, un filtre du désaccord parasite devient obligatoire avant C5c.
- P5 fuite : modèles R1w identiques si les `after` des sondes sont perturbés, 24/24.
- P6 (rapporté) : R2 − R1w conservation ≥ +0,10 sinon « la persistance entre inductions n'apporte rien à cette échelle ».
- **Passage à C5b : P1 ∧ P2 ∧ P3 ∧ P5.** Sinon arrêt de l'extension et identification du déficit (génération / conservation / sélection / désaccord parasite) ; aucun seuil modifié a posteriori.
Interprétation : la situation A (hypothèse absente) n'est pas un échec de la sélection ; la situation B n'est pas un échec du désaccord ; l'absence d'amélioration n'est interprétée que dans les états où une expérience discriminante existe.

## Hors périmètre de C5a (spécifié pour la suite, non évalué ici)
- Détection autonome d'inadéquation du langage (§10) : à concevoir en C5c sur événements tenus à part par l'agent (hold-out interne) ; la précision d'entraînement (0,97 sur règle non représentable) est reconnue non fiable ; l'impossibilité de représentation sera établie séparément.
- **C5b** (planification épistémique) : mémoire d'un graphe de transitions observées (état = signature perçue), sous-but produit par l'incertitude (état accessible où Dw > 0), plan = plus court chemin dans le graphe observé, exécution réelle de chaque action (aucune téléportation), révision si une transition diffère, coût total comptabilisé ; contrôles : aléatoire, frontière, nouveauté, discriminant à 1 action, planificateur avec la même mémoire mais objectif non épistémique (atteindre un état de nouveauté), contrôle privilégié ; valeur d'une séquence = Dw attendu à l'état cible / (1 + longueur), sans autre coefficient. Critère d'entrée : passage C5a.
- **C5c** : niveaux de difficulté indépendants (immédiat, 1 puis plusieurs préparations, expériences rares, risque, aucune expérience accessible, mondes triviaux conservés), courbes d'acquisition. Critère d'entrée : instruments C5b validés et distribution de difficulté gelée.
- **C5d** : confirmation cogd sur nouvelles graines (C5 salt), uniquement si C5b/c démontrent conservation, sélection discriminante, construction des états nécessaires et bénéfice à budget d'interaction comparable (B3 en référence).
