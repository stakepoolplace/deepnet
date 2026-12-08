# Rapport V18 — C5a (conservation des hypothèses et désaccord, états construits)

Préenregistrement `PREREGISTRATION_V18_C5A.md` (hachages `freeze-c5a.txt`), 24 mondes (graines 201–224, 8 par T), aucune exploration, instruments `dissoc`/T jamais fournis au moteur. Sortie : `c5a-analysis.txt`.

## Verdict : PASSAGE À C5b NON ATTEINT (P1 ✓, P2 ✗, P3 ✗, P5 ✓). L'extension s'arrête ici conformément au préenregistrement.

| Critère | Résultat | Seuil | Verdict |
|---|---|---|---|
| P1 génération de la famille vraie | 0,958 [0,875 ; 1,000] | ≥ 0,90 | atteint |
| P2 conservation R1w | 0,750 [0,583 ; 0,917] | ≥ 0,80 | non atteint |
| P2 R1w − R0 | +0,083 [−0,167 ; +0,333] | ≥ +0,15, IC > 0 | non atteint |
| P3 top-1 discriminant R1w/Dw | 0,347 [0,181 ; 0,514] | ≥ 0,60 | non atteint |
| P3 AUC (conditionnel à la rétention) | 0,696 [0,612 ; 0,782] | ≥ 0,70 | non atteint (de peu) |
| P3 R1w/Dw − R0/Du (top-1) | +0,326 [+0,167 ; +0,495] | ≥ +0,25, IC > 0 | atteint seul |
| P5 fuite (sondes) | 24/24 identiques | 100 % | atteint |
| P4 fausses annonces (rapporté) | 0,615 [0,417 ; 0,792] | ≤ 0,25 | non atteint |
| P6 persistance R2 − R1w (rapporté) | −0,042 [−0,125 ; 0,000] | ≥ +0,10 | non atteint |

Les résultats des pilotes (conservation 1,0 ; top-1 0,56) ne se sont pas répliqués : ils étaient optimistes (8 graines).

## Lecture par capacité
1. **Générer** : la bonne famille est générée dans 96 % des mondes. Ce n'est pas le goulot.
2. **Conserver** : 75 % avec R1w, 67 % avec la rétention actuelle R0 (différence non distincte de zéro) ; R1 étroit : 42 %. Dépend de T : `ori` 0,50 contre 0,88 pour `col` et `shpr`. À 150 événements, l'espace contient ≈ 11 classes observationnelles et ≈ 930 variantes syntaxiques dans Δ : la vraie explication est noyée parmi de nombreuses explications observationnellement distinctes mais fortuites.
3. **Identifier l'expérience discriminante** : la pondération par plausibilité est la seule composante efficace (Dw contre Du à R1w : 0,035 → 0,347 ; contre R0/Du : +0,326 [+0,167 ; +0,495], seuil +0,25 atteint) mais le niveau absolu (0,35) reste loin de 0,60. 77 % des actions à désaccord non nul ne dissocient pas (désaccord parasite), et dans un monde sans aucune expérience discriminante le moteur en annonce une dans 62 % des états : il ne sait pas dire « aucune expérience disponible ».
4. **Persistance entre inductions** : aucun bénéfice (−0,042) ; cohérent avec l'audit (re-induction depuis zéro suffit à cette échelle). Distinguer persistance de conservation simultanée : la conservation simultanée large est utile, la persistance non.
5. Situations (R1w, monde à chimère, 96 états) : A (absente) 25 %, B 19 %, C 56 %. A ne relève pas de la sélection.

## Déficit responsable (identifié, non corrigé)
Ni la génération ni la persistance, mais (i) la **conservation sous bruit** de nombreuses explications fortuites à petit effectif et (ii) la **pertinence du désaccord** : sans notion de plausibilité fine ni de pertinence fonctionnelle, la plupart des divergences sont parasites. Les trois leviers suggérés (non testés, à préenregistrer séparément) : pondération du désaccord par évidence indépendante (par ex. nombre de contre-exemples, support par propriété), regroupement des modèles par *famille de mécanisme* (pas par signature de sondes) avant le calcul du désaccord, détection de l'absence d'expérience discriminante par seuil sur la masse plutôt que sur D > 0.

## Limites
Monde minimal unique (4 familles de rivales), 24 mondes, états construits avec main imposée (le clic discriminant doit exister dans l'état) ; la probabilité de rétention dépend de Δ, K fixés par pilotage ; Dw et He sont des pseudo-poids non calibrés ; l'historique temporel n'est pas rejoué pour sondes et candidats (approximation connue). Aucune conclusion sur l'exploration autonome, la planification épistémique (C5b) ni cogd (C5d) : non évaluées. Les données C5a (graines 201–224) deviennent diagnostiques.
