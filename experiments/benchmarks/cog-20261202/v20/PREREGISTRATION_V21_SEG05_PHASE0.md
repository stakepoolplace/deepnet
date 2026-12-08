# PRÉENREGISTREMENT V21 — SEG-05 phase 0 : localisation des erreurs longues de SEG-04 — 2026-12-06
Directive « Réorganisation développementale… » §1. Diagnostic : pas d'entraînement nouveau. Les 12 modèles du pilote P1 (S1, S2, S3, S4 × unités (1, 17), (2, 3), (3, 5)) sont reconstruits à l'identique par `Seg05Diag`.
- Code `Seg05` inchangé. Classes `/tmp/icl-rel47` + `/tmp/icl-rel49`.
- La reproduction est contrôlée sur la mesure « K8 » du journal P1 : un écart > 0,005 rend le diagnostic non valide pour le modèle concerné.
- **Déclaration** : un essai du diagnostic sur S2 (1, 17), sans ventilation par profondeur d'arbre, a été exécuté avant la rédaction (`seg05/diag_smoke/`). Ses résultats sont connus :
  - pas de fragment chevauchant ; regroupements fonctionnellement parfaits ;
  - oracle de frontières ≈ découpage propre (0,86 contre 0,855 à K = 8) ;
  - pli gauche 0,975.
  Les règles ci-dessous sont donc écrites en connaissance de ce cas, mais avant les 11 autres.

## Défaut d'instrument constaté (erratum à part)
- Dans `Seg05`, `accT1(m, 6 | 8, mode = 2)` utilise le mode LONG d'`AbsWorld`, qui tire K uniformément entre 6 et 11 sans tenir compte de l'argument. « K6 » et « K8 » de SEG-04 sont donc deux échantillons de la même distribution K = 6–11.
- Le diagnostic mesure K **exact** de 1 à 10.

## Mesures (n = 200 flux par K, graines fixes 5000 + K et 6000 + K)
1. **Candidats incorrects** : composition de la bibliothèque active (mots, regroupements de mots entiers, fragments chevauchants).
2. **Sélection** : comparaison S1/S2 (même proposition) et S3.
3. **Frontières** :
   - classe du découpage de chaque flux (exact / regroupé / chevauchant) et exactitude par classe ;
   - **oracle de frontières** : découpage forcé aux vrais mots, avec les plongements et l'opérateur du modèle.
4. **Représentation fonctionnelle** : exactitude de chaque unité utilisée, appliquée seule depuis les 6 états et pondérée par l'usage (K = 8).
5. **Composition** :
   - exactitude par K pour trois parenthésages : aléatoire (celui de l'évaluation SEG-04), pli gauche, équilibré ;
   - décodage des états intermédiaires du pli gauche ;
   - **oracle de composition intermédiaire** : l'état à la profondeur K − 1 ou K/2 est remplacé par la représentation propre de l'état vrai ;
   - exactitude par profondeur d'arbre (parenthésage aléatoire, frontières oracles). À l'entraînement, K ≤ 4, donc la profondeur est ≤ 4.
6. **Sélections oracles** sans réentraînement : retrait des fragments chevauchants, ou retrait des regroupements.

## Règles d'attribution (pour S2, K = 8 exact, parenthésage aléatoire ; attribution retenue si vraie dans au moins 2/3 des unités)
- **Frontières et sélection** : oracle de frontières − découpage propre ≥ 0,05, ou sélection oracle ≥ découpage propre + 0,05.
- **Représentation** : exactitude des unités seules < 0,95 pour une catégorie représentant au moins 10 % des jetons.
- **Composition sous parenthésage non vu** : les trois conditions suivantes sont requises :
  - le pli gauche avec frontières oracles dépasse le parenthésage aléatoire d'au moins 0,05 ;
  - l'exactitude pour les profondeurs d'arbre ≤ 4 est ≥ 0,95 ;
  - celle pour les profondeurs ≥ 6 est inférieure d'au moins 0,10.
- **Accumulation** : la dernière étape, quand l'étape précédente est correcte, est < 0,95 dans le pli gauche, ou les oracles intermédiaires améliorent le résultat d'au moins 0,05.
- Plusieurs attributions peuvent être retenues simultanément.

## Conséquences préenregistrées pour la suite
- **Si les frontières ou la sélection ne sont pas retenues** :
  - le critère K8 de SEG-04 ne mesure pas la segmentation ;
  - SEG-05 (réorganisation) sera évalué sur des mesures sensibles à la segmentation : T3 à budget, F1, substitution, nouvelles réalisations, exactitude à K ≤ 4 sous les trois parenthésages, frontières oracles comme plafond ;
  - la composition profonde sera traitée séparément par les régimes D0–D3, qui portent sur l'organisation des expériences (dont la longueur progressive).
- **Si les frontières ou la sélection sont retenues** : SEG-05 cible ces erreurs ; la fusion et la subdivision sont évaluées par leurs conséquences fonctionnelles.
