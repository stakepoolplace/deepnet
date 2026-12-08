# Préenregistrement V18 — C5a′ : organisation hiérarchique des hypothèses et pertinence du désaccord

Gelé avant les exécutions confirmatoires. Les données C5a (graines 201–224), les pilotes C5 et les graines de développement 401–412 (seuil d'abstention, choix de E, vérification des instruments) sont diagnostiques. La conclusion de C5a reste inchangée (verdict P3 : AUC non arrondie 0,695602 < 0,70 ; `c5a-auc-unrounded.txt`) et limitée aux états construits d'un seul monde minimal.

## Hypothèse (non démontrée)
L'architecture confond diversité syntaxique et diversité d'explications : la masse d'une explication croît avec son nombre de variantes. Une organisation en familles (cœur relationnel) avec pondération invariante au nombre de variantes devrait (i) rendre la plausibilité invariante à la duplication, (ii) réduire les faux désaccords, (iii) sans dégrader la sélection des expériences réellement discriminantes.

## Instruments (code gelé : `world5.py`, `hyp5.py` [C5, inchangés], `world6.py`, `hyp6.py`, `c5ap.py`, `c5ap_fam.py`, analyses)
- Mondes (instruments hors moteur) : **eq** (égalité d'une propriété T), **and** (conjonction T ∧ T2, représentable : eq ∧ eq ∧ zone de main), **ctx** (T à gauche, T2 à droite : NON représentable par une règle unique ; situation d'insuffisance du registre). Pilote non retenu : `conj` à lampe (le moteur n'en génère aucune règle correcte sur 4/4 mondes de pilotage, cause non investiguée).
- États construits : 150 événements aléatoires sans intervention dissociante ; pour chaque (acteur j) un état à main imposée, préfixe réel exécuté, candidats = clics sur chaque entité (historique propagé). Mondes jumeaux sans chimère (eq, and).
- **Correction fonctionnelle** (nouveau critère de rétention/génération, justifié : l'égalité `eq(T)` seule n'est pas fonctionnellement correcte car Y peut être un acteur resté en place ; C5a la comptait par famille) : une hypothèse est correcte si ses prédictions égalent le résultat vrai sur toutes les portes de tous les états construits. Le critère par famille de C5a est rapporté en parallèle.
- Registre hiérarchique : recherche, pool « composition » et MDL = C5 (hyp5) ; Δ = 16 bits ; ≤ 12 familles, ≤ 6 variantes/famille ; sondes avec historique (≤ 3 événements du préfixe réel). **Famille = cœur relationnel** (ensemble des littéraux eq/lt/regEq, attributs comme variables) ; sans cœur : famille « const » par attributs contraints. Aucune catégorie couleur/forme/orientation. Variantes fusionnées si même extension et même signature d'intervention, conservées sinon.
- Conditions : **A** = R0/Du (C5a) ; **B** = R1w/Dw (C5a) ; **Z** = registre hiérarchique, poids plats par modèle (référence à registre identique) ; **G** = regroupement sans normalisation (famille = somme des poids des modèles) ; **C** = regroupement + poids de famille indépendant du nombre de variantes, désaccord entre familles D1 ; **D** = C + poids ∝ 2^-(bits de structure + contre-exemples DISTINCTS plafonnés à 16), sans terme de code d'étiquettes (pas de double comptage) ; **E** = abstention : on s'engage ssi D1 ≥ θ, θ = 0,15 fixé sur graines de développement (critère de Youden, `theta.json`) ; E s'applique à **C** (meilleure condition sur développement : top-1 0,44 contre 0,28 pour D). Contrôles : hasard (espérance = part de clics discriminants), **Cor** et **Dor** (oracle de conservation : bonne hypothèse ajoutée au registre si elle a été générée, sans que le moteur sache laquelle), oracle de sélection (une action discriminante existe-t-elle et le registre y voit-il un désaccord).
- Désaccord à deux niveaux : D1 (entre familles) primaire ; D2 (interne aux familles) rapporté.
- Pseudo-poids : ni les poids ni D ne sont des probabilités épistémiques.

## Échantillons (graines nouvelles) et mesures
eq : graines 601–636 (36 mondes, 12 par T) ; and : 701–724 (24) ; ctx : 801–824 (24, insuffisance) ; tests FAM : 601–636. Unité = monde ; IC95 % bootstrap 10 000. Taille choisie pour distinguer des effets ≥ 0,15 sur des proportions ; les effets plus petits ne seront pas interprétés. Mesures : génération, conservation (fonctionnelle et par famille), top-1 discriminant sur (1) tous les états en comptant l'abstention correcte, (2) états où la bonne hypothèse est présente, (3) états à expérience disponible, (4) les deux, avec espérance du hasard ; AUC ; désaccord parasite ; fausses annonces ; rappel ; couverture ; précision d'engagement ; calcul ; par T.

## Seuils
Références C5a (appliquées au monde eq, **fonctionnelles**) : génération ≥ 0,90 ; conservation (meilleure condition) ≥ 0,80 ; top-1 (états à expérience disponible) ≥ 0,60 ; AUC ≥ 0,70 ; fuite : aucune.
- R1 invariance (FAM-01/06, copies ×20 d'une famille, la meilleure puis la dernière) : pour fam et famcx, action choisie modifiée ≤ 0,02 des états et décalage de D ≤ 10⁻⁶ ; le test doit être sensible : ≥ 0,05 de changement d'action ou décalage ≥ 0,02 pour les poids plats, sinon le test est jugé non informatif.
- R2 invariance à l'ordre de génération et au renommage (échange col↔ori) : même action ≥ 0,95.
- R3 faux positifs (eq, monde sans expérience discriminante) : C ≤ 0,70 × B, avec IC95 % de la différence appariée < 0. (and : C ≤ 0,80 × B.)
- R4 préservation : C − B (top-1, états à expérience disponible) : moyenne ≥ −0,05 et borne basse ≥ −0,10 (eq et and).
- R5 gain sur le hasard : C top-1 − espérance du hasard ≥ +0,20, IC > 0.
- R6 effet de la normalisation : C − B ≥ +0,10, IC > 0 (hypothèse centrale de gain de sélection).
- R7 effet des contre-exemples : D − C ≥ +0,05, IC > 0.
- R8 abstention E[C] : fausses annonces ≤ 0,20 ; rappel (états discriminants) ≥ 0,40 ; top-1 conditionnel à l'engagement ≥ 0,60. L'abstention systématique n'est pas un succès (rappel).
- R9 insuffisance (ctx) : famille de tête de précision équilibrée sur hold-out interne < 0,80 dans ≥ 50 % des mondes ctx et ≤ 20 % des mondes eq.
- Fuite : registres hiérarchiques identiques si les `after` des sondes sont perturbés, 100 %.
- **Passage à C5b : références ∧ R1 ∧ R2 ∧ R3 ∧ R4 ∧ R5 ∧ R8 ∧ fuite.** R6, R7, R9 sont des tests d'hypothèse rapportés (leur échec n'est pas une condition d'arrêt mais est interprété). Une augmentation de rétention qui dégrade la sélection (R4 échoué) n'est pas un succès. Sinon : arrêt et identification du déficit ; aucun seuil modifié a posteriori.
- Distinctions : hypothèse absente (échec de génération) ≠ conservation ≠ sélection ; l'absence de désaccord sans expérience discriminante n'est pas un échec de sélection ; l'« oracle » n'est pas une capacité autonome.

## Hors périmètre
Exploration autonome, planification épistémique (C5b), acquisition active (C5c), confirmation cogd (C5d), extension du langage (opérateurs de seuil). Aucune étape suivante sans passage.
