# Bilan transversal V12 → V18 (décembre 2026)

Établi sur les rapports, errata et préenregistrements du dépôt (`experiments/benchmarks/cog-20261202/`). Aucune donnée réservée ni split de test consultés.

## 1. Capacités réellement démontrées
- Planification efficace quand les relations fournies sont exactes (v12–v16 : ≈ 11 actions/niveau contre ≈ 127, périmètre Key).
- Égalité d'attributs avec abstraction des identités et rejet de l'analogie superficielle (v17, LANG).
- Dans des mondes minimaux (C5a′/C5a″, états construits) : **génération** de la règle fonctionnellement correcte par le moteur (0,94–0,96, mesurée par le corps) comme par une énumération exhaustive bornée ; **conservation** par rétention adaptative (0,92 contre 0,56 pour le plafond actuel) ; invariance à la duplication, à l'ordre de génération et au renommage ; réduction des fausses annonces d'expérience par regroupement en familles et abstention (0,05 contre 0,58).
- Mesure : l'objectif/étiquette est un facteur limitant (C3 : objectif restreint aux portes +0,331) ; le rééquilibrage générique aide (C3/C4 : +0,12 à +0,19).

## 2. Corrections de défauts logiciels / de mesure (non des capacités)
Perceur v17 (coupe à la ligne 60 : v18 phase 1, +0,224) ; collision d'identité d'effet « cadre » (59 % des ouvertures mal étiquetées : C4, +0,019 seulement sur le moteur) ; critère par famille de C5a surestimant la qualité ; critère binaire p ≥ 0,5 de C5a′ sous-estimant la génération (0,44 → 0,94 par corps) ; ordre d'attributs déterministe (biais `col` en premier) ; bugs de scripts consignés dans les errata.

## 3. Améliorations comportementales (sans validation de capacité)
v16 (attribution/révision, mémoire) : moins de comportements pathologiques sans bénéfice démontré sur BAN. Rééquilibrage B3 (C4) : bon gain, mais indistinguable de la décomposition combinée. Regroupement en familles : moins de faux désaccords, sélection inchangée.

## 4. Hypothèses scientifiques réfutées ou non soutenues
Perception comme goulot (C2 : +0,006) ; budget de recherche (×4 : +0,034 ; N=2000 sans effet) ; pondération générique O (+0,089 < 0,10) ; sélection par validation croisée (−0,001) ; décomposition par cibles marginales (dégradation) ; contre-exemples distincts pondérés (D < C : −0,17) ; mesure de désaccord probabiliste (+0,017) ; persistance entre inductions (−0,04) ; « le moteur ne génère pas la bonne règle » (réfuté en C5a″ : génération 0,94 et un énumérateur exhaustif ne fait pas mieux) ; seuil binaire comme cause principale (2,8 % des mondes).

## 5. Résultats non évaluables ou indéterminés
Régimes `succ ≠ 0` (D/E, C2–C4 ; ≤ 0,63) ; SEQ (v17/v18) ; H7 préservation des relations vraies (aucun Key ne fait échouer une relation vraie) ; révision après intervention (FAM-10 : aucune action réellement discriminante) ; mondes à lampe (étiquette mélangée puis identifiabilité) ; exploration autonome, planification épistémique, confirmation cogd : **jamais évaluées**.

## 6. Limitations récurrentes du moteur d'induction
(1) **Objectif poolé** : une seule cible « l'entité cliquée change » mélange des réponses fonctionnellement différentes (C3, C4, lampe, feuille impure p<0,5). (2) **Dilution de plausibilité** : avec des dizaines de familles, la bonne famille a un poids négligeable et le désaccord est dominé par des alternatives fortuites ; la conservation (R2) ne suffit pas, la sélection reste ≈ 0,5. (3) **Pas de signal d'insuffisance** : aucune règle ≤ 3 littéraux n'est refusée à 7 positifs ; le moteur ne dit jamais « je n'ai pas la bonne famille » (ctx non détecté). (4) **Une seule règle par rang / un seul existentiel Y** : expressivité limitée (ctx, conditions à second objet). (5) **Fragilité à petit effectif** (5–10 positifs) et instabilité inter-contrôles.

## 7. Une nouvelle correction locale est-elle justifiée ?
Pas sous la forme « C5a‴ » (autre mesure de désaccord, autre seuil, autre regroupement) : les trois ont été testées et n'apportent pas ce qui manque. Les données ne justifient pas non plus de remplacer le mécanisme d'induction : l'alternative exhaustive la plus simple fait aussi bien (génération, sélection), avec une multiplicité plus grande, donc le goulot n'est pas l'algorithme de recherche mais la **structure du problème** (étiquette poolée, évidence faible, absence d'estimation d'incertitude épistémique sur les familles). Si la recherche se poursuit, les directions justifiées par le bilan sont : (a) apprentissage par **réponses décomposées dans des mondes non minimaux** (le mélange de réponses reste non résolu hors des mondes jouets), (b) **évidence calibrée par famille** (comptage de tests discriminants réalisés, pas bits MDL) pour la sélection d'expérience, (c) un **critère d'insuffisance fondé sur des tests discriminants déjà effectués** plutôt que sur la couverture de positifs. Ces trois points demandent une nouvelle hypothèse préenregistrée ; aucun n'est lancé. Aucune de ces études n'a testé l'effet d'une exploration active sur l'acquisition — la question centrale de C5 reste ouverte.
